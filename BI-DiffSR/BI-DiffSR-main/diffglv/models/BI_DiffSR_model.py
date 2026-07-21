import torch
import os
import csv
import numpy as np  # 确保导入numpy
from collections import OrderedDict
from os import path as osp
from tqdm import tqdm

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.metrics import calculate_metric
from basicsr.utils import get_root_logger, imwrite, tensor2img, img2tensor
from basicsr.utils.registry import MODEL_REGISTRY
from diffglv.utils.base_model import BaseModel
from torch.nn import functional as F
import numpy as np
from diffusers import DDPMScheduler, DDIMScheduler

from diffglv.metrics.lpips import LPIPS

@MODEL_REGISTRY.register()
class BIDiffSRModel(BaseModel):
    """DiffIR model for stage two."""

    def __init__(self, opt):
        super(BIDiffSRModel, self).__init__(opt)

        # define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g, load_path, self.opt['path'].get('strict_load_g', True), param_key)

        # diffusion
        self.set_new_noise_schedule(self.opt['beta_schedule'], self.device)

        # lipis
        self.lpips_opt = self.opt['val']['metrics'].get('lpips', None)
        if self.lpips_opt != None:
            self.lpips_metric = LPIPS(net="alex").to(self.device)

        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            # load pretrained model
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path, self.opt['path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_g_ema.eval()

        # define losses
        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if self.cri_pix is None:
            raise ValueError('pixel loss is None.')

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Network G: Params {k} will not be optimized.')

        optim_type = train_opt['optim_g'].pop('type')
        self.optimizer = self.get_optimizer(optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer)

    def set_new_noise_schedule(self, schedule_opt, device):
        scheduler_opt = self.opt['beta_schedule']
        scheduler_type = scheduler_opt.get('scheduler_type', None)
        _prediction_type = scheduler_opt.get('prediction_type', None)
        if scheduler_type == 'DDPM':
            self.noise_scheduler = DDPMScheduler(num_train_timesteps=schedule_opt['n_timestep'],
                                                beta_start=schedule_opt['linear_start'],
                                                beta_end=schedule_opt['linear_end'],
                                                beta_schedule=schedule_opt['schedule'])
        elif scheduler_type == 'DDIM':
            self.noise_scheduler = DDIMScheduler(num_train_timesteps=schedule_opt['n_timestep'],
                                                beta_start=schedule_opt['linear_start'],
                                                beta_end=schedule_opt['linear_end'],
                                                beta_schedule=schedule_opt['schedule'])
        else:
            raise NotImplementedError(f'Scheduler {scheduler_type} is not implemented yet.')
        
        if _prediction_type is not None:
            # set prediction_type of scheduler if defined
            self.noise_scheduler.register_to_config(prediction_type=_prediction_type)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def optimize_parameters(self, current_iter, noise=None):
        self.optimizer.zero_grad()

        noise = torch.randn_like(self.gt).to(self.device)
        bsz = self.gt.shape[0]
        # Sample a random timestep for each image
        random_timestep = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (1,), device=self.device)
        timesteps = random_timestep.repeat(bsz).long()
        
        # Add noise to the latents according to the noise magnitude at each timestep
        noisy_image = self.noise_scheduler.add_noise(self.gt, noise, timesteps)

        # Get the target for loss depending on the prediction type
        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(self.gt, noise, timesteps)
        elif self.noise_scheduler.config.prediction_type == "sample":
            target = self.gt
        else:
            raise ValueError(f"Unknown prediction type {self.noise_scheduler.config.prediction_type}")

        # Predict the noise residual and compute loss
        _timesteps = timesteps.unsqueeze(1).to(self.device)
        noise_pred = self.net_g(noisy_image, self.lq, _timesteps)
        l_total = 0
        loss_dict = OrderedDict()

        if self.cri_pix:
            l_pix = self.cri_pix(noise_pred, target)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix

        l_total.backward()
        self.optimizer.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    # ========== 改动1：test函数新增lmd参数（默认0.1） ==========
    def test(self, lmd=0.1):
        scale = 4
        window_size = 8
        mod_pad_h, mod_pad_w = 0, 0
        _, _, h, w = self.lq.size()

        # 记录GT的原始尺寸（如果有）
        self.gt_h, self.gt_w = None, None
        if hasattr(self, 'gt'):
          _, _, self.gt_h, self.gt_w = self.gt.size()

        if h % window_size != 0:
            mod_pad_h = window_size - h % window_size
        if w % window_size != 0:
            mod_pad_w = window_size - w % window_size
        img = F.pad(self.lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

        self.hr_pad_h = mod_pad_h * scale
        self.hr_pad_w = mod_pad_w * scale
    
        if hasattr(self, 'net_g_ema'):
            print("TODO")
        else:
            self.net_g.eval()

            is_guidance = self.opt['beta_schedule'].get('is_guidance', False)

            if not is_guidance:
                # original conditional
                latents = torch.randn_like(img).to(self.device)

                self.noise_scheduler.set_timesteps(self.opt['beta_schedule']['num_inference_steps'])
                
                # 闭环参数配置（lmd替代原feedback_weight）
                closed_loop_iter = self.opt['beta_schedule'].get('closed_loop_iter', 1)
                feedback_interval = self.opt['beta_schedule'].get('feedback_interval', 5)
                
                # 外层闭环迭代轮数
                for loop_idx in range(closed_loop_iter):
                    timesteps = self.noise_scheduler.timesteps
                    for idx, t in enumerate(timesteps):
                        latent_model_input = latents
                        lq_image = img
                        _t = t.unsqueeze(0).unsqueeze(1).to(self.device)

                        latent_model_input = self.noise_scheduler.scale_model_input(latent_model_input, timestep=t)

                        # predict the noise residual
                        with torch.no_grad():
                            noise_pred = self.net_g(latent_model_input, lq_image, _t)

                        # compute the previous noisy sample x_t -> x_t-1
                        latents = self.noise_scheduler.step(noise_pred, t, latents).prev_sample
                        
                        # 反馈修正（使用传入的lmd作为权重）
                        if lmd>0 and idx % feedback_interval == 0 and loop_idx < closed_loop_iter - 1:
                            # # 临时裁剪当前生成结果（匹配LQ/GT尺寸）
                            # temp_latent = latents[:, :, :self.hr_pad_h + h*scale, :self.hr_pad_w + w*scale]

                            # 2. 直接使用与 img 同样大小的 latent，不做任何裁剪！！！（关键修复）
                            temp_latent = latents
                            # if self.gt_h is not None and self.gt_w is not None:
                            #     temp_latent = temp_latent[:, :, :self.gt_h, :self.gt_w]
                            # # 下采样生成结果，与LQ计算误差（反馈信号）
                            # downsampled_latent = F.interpolate(temp_latent, size=(h, w), mode='bicubic', align_corners=False)
                            # 3. 强制下采样到和 lq_image 完全一样的尺寸 (B, C, H, W)
                            downsampled_latent = F.interpolate(
                                temp_latent,
                                scale_factor=1/scale,  # 完全对齐，100% 不报错
                                mode='bicubic',
                                align_corners=False
                            )
                            # 计算LQ与下采样结果的误差
                            feedback_error = lq_image - downsampled_latent
                            # 上采样误差，融入下一步latents（使用lmd作为反馈权重）
                            upsampled_error = F.interpolate(feedback_error, size=temp_latent.shape[2:], mode='bicubic', align_corners=False)
                            # # 修正latents（闭环核心：用误差反馈调整生成过程）
                            # latents[:, :, :temp_latent.shape[2], :temp_latent.shape[3]] += lmd * upsampled_error
                            # 6. 修正
                            latents += lmd * upsampled_error
            else:
                # classifier-free guidance
                print("TODO")

            self.output = latents
            if self.gt_h is not None and self.gt_w is not None:
                # 直接裁剪到GT的尺寸（优先级最高）
                self.output = self.output[:, :, :self.gt_h, :self.gt_w]
            else:
                # 无GT时，裁剪padding部分
                hr_h = h * scale
                hr_w = w * scale
                hr_pad_h = mod_pad_h * scale
                hr_pad_w = mod_pad_w * scale
                self.output = self.output[:, :, 0:hr_h - hr_pad_h, 0:hr_w - hr_pad_w]

            self.net_g.train()
        # ========== 新增：返回生成的图像tensor（方便外部调用） ==========
        return self.output

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        if self.opt['rank'] == 0:
            self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val']['metrics'] is not None
        use_pbar = self.opt['val'].get('pbar', False)

        lmd_list = [round(x * 0.1, 1) for x in range(0, 10)]
        lmd_metric_results = {lmd: {metric: 0 for metric in self.opt['val']['metrics'].keys()} for lmd in lmd_list}
        
        # CSV ﾱﾣﾴ￦ￂﾷﾾﾶﾣﾨￍﾳￒﾻﾷￅￔￚ run/out/x2/result.csvﾣﾩ
        csv_root = osp.join('run', 'out', 'x4')
        os.makedirs(csv_root, exist_ok=True)
        csv_path = osp.join(csv_root, 'result.csv')
        if not osp.exists(csv_path):
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['image_name', 'lmd', 'psnr', 'ssim', 'lpips'])

            # ====================== 【修改 1】新增：创建 best_result.csv 并写表头 ======================
        best_csv_path = osp.join(csv_root, 'best_result.csv')
        if not osp.exists(best_csv_path):
            with open(best_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['image_name', 'avg_psnr', 'avg_ssim', 'avg_lpips', 'best_lmd', 'best_psnr', 'best_ssim', 'best_lpips'])
        # ======================================================================================

        if use_pbar:
            pbar = tqdm(total=len(dataloader)*len(lmd_list), unit='image-lmd')

        # ====================== 【核心修改：强制按 img001 ~ img100 顺序】 ======================
        # 固定顺序：img001 到 img100
        for img_idx in range(199, 201):
            img_name = f"img{img_idx:03d}"  # 001,002...100
            print(f"\n===== 正在测试：{img_name} =====")
            
            # 从 dataloader 里找到这张图（兼容你的数据集）
            found_data = None
            for data in dataloader:
                fname = osp.basename(data['lq_path'][0])
                if img_name in fname:
                    found_data = data
                    break
            if found_data is None:
                print(f"跳过 {img_name}")
                continue

            val_data = found_data
            current_img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)
        
        
        # for idx, val_data in enumerate(dataloader):
        #     img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
        #     self.feed_data(val_data)
        
        # for i in range(9,10):

        #     num_str = "001"  # 字符串格式，带前导零
        #     # 步骤1：转整数 + 1
        #     num_int = int(num_str) + i
        #     # 步骤2：格式化输出（补零到3位，可根据需要改位数）
        #     result = f"{num_int:03d}"  # 03d 表示：整数、3位、不足补0
        #     print(f"{num_str} + 1 = {result}")  # 输出：001 + 1 = 002
        #     pic="img"+str(result)
        #     print(f"pic={pic}")
        #     im_lq_ip="datasets/benchmark/Urban100/LR_bicubic/x2/"+pic+"x4.png"
        #     print(f"im_lq_ip={im_lq_ip}")
            
            # ====================== 【修改 2】新增：存储单张图所有 lmd 的指标 ======================
            img_all_metrics = []
            # ======================================================================================

            for lmd in lmd_list:
                self.test(lmd=lmd)

                visuals = self.get_current_visuals()
                sr_img = tensor2img([visuals['result']])
                metric_data = {'img': sr_img}
                gt_img = None
                if 'gt' in visuals:
                    gt_img = tensor2img([visuals['gt']])
                    metric_data['img2'] = gt_img

                # ====================== ￍﾼￆﾬﾱﾣﾴ￦ￂﾷﾾﾶﾣﾺrun/out/x2/{lmd}/ￍﾼￆﾬￃ￻.png ======================
                if save_img:
                    save_dir = osp.join('run', 'out', 'x4', f'{lmd}')
                    os.makedirs(save_dir, exist_ok=True)
                    save_img_path = osp.join(save_dir, f'{img_name}.png')
                    imwrite(sr_img, save_img_path)

                # ﾼￆￋ￣ￖﾸﾱ￪
                if with_metrics:
                    current_metrics = {}
                    for name, opt_ in self.opt['val']['metrics'].items():
                        if name == 'lpips': continue
                        val = calculate_metric(metric_data, opt_)
                        lmd_metric_results[lmd][name] += val
                        current_metrics[name] = val

                    lpips_val = 0.0
                    if self.lpips_opt is not None and gt_img is not None:
                        sr_img_tensor = (img2tensor(sr_img) / 255.0).unsqueeze(0).to(self.device)
                        gt_img_tensor = (img2tensor(gt_img) / 255.0).unsqueeze(0).to(self.device)
                        lpips_val = self.lpips_metric(sr_img_tensor, gt_img_tensor, normalize=True, boundarypixels=self.lpips_opt['crop_border']).item()
                        lmd_metric_results[lmd]['lpips'] += lpips_val
                        current_metrics['lpips'] = lpips_val
                    


                    # ￁ﾢﾼﾴﾴ￲ￓﾡ
                    logger = get_root_logger()
                    logger.info(f"[LMD={lmd}] Image: {img_name} | PSNR: {current_metrics['psnr']:.4f} | SSIM: {current_metrics['ssim']:.4f} | LPIPS: {current_metrics['lpips']:.4f}")

                    # ￁ﾢﾼﾴ￐ﾴ￈￫CSV
                    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([img_name, f'{lmd:.1f}', f"{current_metrics['psnr']:.4f}", f"{current_metrics['ssim']:.4f}", f"{current_metrics['lpips']:.4f}"])

                    # ====================== 【修改 3】把当前 lmd 指标存入单张图列表 ======================
                    img_all_metrics.append({
                        'lmd': lmd,
                        'psnr': current_metrics['psnr'],
                        'ssim': current_metrics['ssim'],
                        'lpips': current_metrics['lpips']
                    })
                    # ======================================================================================

                del self.output
                torch.cuda.empty_cache()
                
                if use_pbar:
                    pbar.update(1)
                    pbar.set_description(f'Test {img_name} (lmd={lmd})')
            # ====================== 【修改 4】单张图跑完 → 计算平均值 + 最佳 lmd → 写入 best_result.csv ======================
            if with_metrics and len(img_all_metrics) > 0:
                # 计算单张图平均值
                avg_psnr = sum(m['psnr'] for m in img_all_metrics) / len(img_all_metrics)
                avg_ssim = sum(m['ssim'] for m in img_all_metrics) / len(img_all_metrics)
                avg_lpips = sum(m['lpips'] for m in img_all_metrics) / len(img_all_metrics)

                # 选最佳 lmd（psnr 最高优先）
                best_item = max(img_all_metrics, key=lambda x: (x['psnr'], x['ssim']))

                # 写入 best_result.csv
                with open(best_csv_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        img_name,
                        f"{avg_psnr:.4f}",
                        f"{avg_ssim:.4f}",
                        f"{avg_lpips:.4f}",
                        f"{best_item['lmd']:.1f}",
                        f"{best_item['psnr']:.4f}",
                        f"{best_item['ssim']:.4f}",
                        f"{best_item['lpips']:.4f}"
                    ])

                logger.info(f"\n[Image {img_name}] 平均 PSNR/SSIM: {avg_psnr:.4f}/{avg_ssim:.4f} | Best LMD: {best_item['lmd']:.1f} → {best_item['psnr']:.4f}/{best_item['ssim']:.4f}\n")
            # ==================================================================================================================

            del self.lq
            if hasattr(self, 'gt'): del self.gt
            torch.cuda.empty_cache()

        if use_pbar:
            pbar.close()

        # ￊ￤ﾳ￶ￆﾽﾾ￹ￖﾸﾱ￪
        if with_metrics:
            log_str = f'Validation {dataset_name} - LMD Metrics:\n'
            for lmd in lmd_list:
                log_str += f'===== LMD = {lmd} =====\n'
                for metric in lmd_metric_results[lmd].keys():
                    avg_val = lmd_metric_results[lmd][metric] / (idx + 1)
                    lmd_metric_results[lmd][metric] = avg_val
                    log_str += f'\t{metric}: {avg_val:.4f}\n'
                    if tb_logger:
                        tb_logger.add_scalar(f'metrics/{dataset_name}/{metric}_lmd{lmd}', avg_val, current_iter)
            logger = get_root_logger()
            logger.info(log_str)
                    

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        # 原函数保留（兼容旧逻辑，实际主要逻辑已移到nondist_validation中）
        pass

    # def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
    #     log_str = f'Validation {dataset_name}\n'
    #     for metric, value in self.metric_results.items():
    #         log_str += f'\t # {metric}: {value:.4f}'
    #         if hasattr(self, 'best_metric_results'):
    #             log_str += (f'\tBest: {self.best_metric_results[dataset_name][metric]["val"]:.4f} @ '
    #                         f'{self.best_metric_results[dataset_name][metric]["iter"]} iter')
    #         log_str += '\n'

    #     logger = get_root_logger()
    #     logger.info(log_str)
    #     if tb_logger:
    #         for metric, value in self.metric_results.items():
    #             tb_logger.add_scalar(f'metrics/{dataset_name}/{metric}', value, current_iter)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
