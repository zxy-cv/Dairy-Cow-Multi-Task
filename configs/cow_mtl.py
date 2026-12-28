"""Final model and 24-epoch optimization settings."""

model = {
    'as_two_stage': True,
    'backbone': {
        'depth': 18,
        'frozen_stages': -1,
        'init_cfg': None,
        'norm_cfg': {
            'requires_grad': True,
            'type': 'BN'
        },
        'norm_eval': False,
        'num_stages': 4,
        'out_indices': (1, 2, 3),
        'style': 'pytorch',
        'type': 'projects.rotated_rtdetr.rotated_rtdetr.ResNetV1dPaddle'
    },
    'bbox_head': {
        'angle_cfg': {
            'start_angle': 0,
            'width_longer': True
        },
        'angle_factor': 3.141592653589793,
        'loss_bbox': {
            'loss_weight': 5.0,
            'type': 'mmdet.models.losses.L1Loss'
        },
        'loss_cls': {
            'alpha': 0.75,
            'gamma': 2.0,
            'iou_weighted': True,
            'loss_weight': 1.0,
            'type':
            'projects.rotated_rtdetr.rotated_rtdetr.RTDETRVarifocalLoss',
            'use_sigmoid': True,
            'varifocal_loss_iou_type': 'hbox_iou'
        },
        'loss_iou': {
            'fun': 'log1p',
            'loss_type': 'kld',
            'loss_weight': 2.0,
            'sqrt': False,
            'tau': 1,
            'type': 'ai4rs.models.losses.GDLoss'
        },
        'num_classes': 1,
        'sync_cls_avg_factor': True,
        'type': 'projects.rotated_rtdetr.rotated_rtdetr.RotatedRTDETRHead'
    },
    'bcs_loss_weight': 1.0,
    'data_preprocessor': {
        'batch_augments': None,
        'bgr_to_rgb': False,
        'boxtype2tensor': False,
        'mean': [103.53, 116.28, 123.675],
        'std': [57.375, 57.12, 58.395],
        'type': 'mmdet.models.data_preprocessors.DetDataPreprocessor'
    },
    'decoder': {
        'angle_factor': 3.141592653589793,
        'layer_cfg': {
            'cross_attn_cfg': {
                'dropout': 0.0,
                'embed_dims': 256,
                'num_levels': 3
            },
            'ffn_cfg': {
                'embed_dims': 256,
                'feedforward_channels': 1024,
                'ffn_drop': 0.0
            },
            'self_attn_cfg': {
                'dropout': 0.0,
                'embed_dims': 256,
                'num_heads': 8
            }
        },
        'num_layers': 3,
        'post_norm_cfg': None,
        'return_intermediate': True
    },
    'dn_cfg': {
        'angle_cfg': {
            'start_angle': 0,
            'width_longer': True
        },
        'angle_factor': 3.141592653589793,
        'box_noise_scale': 1.0,
        'group_cfg': {
            'dynamic': True,
            'num_dn_queries': 100,
            'num_groups': None
        },
        'label_noise_scale': 0.5,
        'noise_mode': 'only_xyxy'
    },
    'encoder': {
        'fpn_cfg': {
            'expansion': 0.5,
            'in_channels': [256, 256, 256],
            'norm_cfg': {
                'requires_grad': True,
                'type': 'BN'
            },
            'out_channels': 256,
            'type': 'projects.rotated_rtdetr.rotated_rtdetr.RTDETRFPN'
        },
        'in_channels': [256, 256, 256],
        'layer_cfg': {
            'ffn_cfg': {
                'act_cfg': {
                    'type': 'GELU'
                },
                'embed_dims': 256,
                'feedforward_channels': 1024,
                'ffn_drop': 0.0
            },
            'self_attn_cfg': {
                'dropout': 0.0,
                'embed_dims': 256,
                'num_heads': 8
            }
        },
        'num_encoder_layers': 1,
        'use_encoder_idx': [-1]
    },
    'neck': {
        'act_cfg': None,
        'in_channels': [128, 256, 512],
        'init_cfg': {
            'a': 2.23606797749979,
            'distribution': 'uniform',
            'layer': 'Conv2d',
            'mode': 'fan_in',
            'nonlinearity': 'leaky_relu',
            'type': 'Kaiming'
        },
        'kernel_size': 1,
        'norm_cfg': {
            'requires_grad': True,
            'type': 'BN'
        },
        'num_outs': 3,
        'out_channels': 256,
        'type': 'mmdet.models.necks.ChannelMapper'
    },
    'num_queries': 100,
    'pcl_classes': 5399,
    'pcl_mix_ratio': 0.5,
    'pcl_momentum': 0.9,
    'pcl_temperature': 0.07,
    'reid_embed_dims': 128,
    'reid_loss_weight': 4.0,
    'reid_triplet_margin': 0.3,
    'test_cfg': {
        'max_per_img': 100
    },
    'train_cfg': {
        'assigner': {
            'match_costs': [{
                'type': 'mmdet.models.task_modules.FocalLossCost',
                'weight': 2.0
            }, {
                'box_format': 'xywha',
                'type':
                'projects.rotated_dino.rotated_dino.match_cost.ChamferCost',
                'weight': 5.0
            }, {
                'fun': 'log1p',
                'loss_type': 'kld',
                'sqrt': False,
                'tau': 1,
                'type': 'projects.rotated_dino.rotated_dino.match_cost.GDCost',
                'weight': 2.0
            }],
            'type':
            'mmdet.models.task_modules.HungarianAssigner'
        }
    },
    'type': 'mmdet.DairyCowMultiTask',
    'with_box_refine': True
}

optim_wrapper = {
    'clip_grad': {
        'max_norm': 0.1,
        'norm_type': 2
    },
    'optimizer': {
        'lr': 0.0001,
        'type': 'torch.optim.adamw.AdamW',
        'weight_decay': 0.0001
    },
    'paramwise_cfg': {
        'bypass_duplicate': True,
        'custom_keys': {
            'backbone': {
                'lr_mult': 0.1
            },
            'backbone.layer1.0.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer1.0.downsample.1': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer1.1.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer1.1.downsample.1': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer2.0.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer2.0.downsample.2': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer2.1.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer2.1.downsample.2': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer3.0.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer3.0.downsample.2': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer3.1.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer3.1.downsample.2': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer4.0.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer4.0.downsample.2': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer4.1.bn': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            },
            'backbone.layer4.1.downsample.2': {
                'decay_mult': 0.0,
                'lr_mult': 0.1
            }
        },
        'norm_decay_mult': 0
    },
    'type': 'mmengine.optim.optimizer.OptimWrapper'
}

param_scheduler = [{
    'begin': 0,
    'by_epoch': False,
    'end': 100,
    'start_factor': 0.001,
    'type': 'LinearLR'
}, {
    'T_max': 24,
    'begin': 0,
    'by_epoch': True,
    'end': 24,
    'eta_min_ratio': 0.01,
    'type': 'CosineAnnealingLR'
}]

randomness = {'deterministic': False, 'seed': 2026}

default_hooks = {
    'checkpoint': {
        'by_epoch': True,
        'interval': 8,
        'max_keep_ckpts': -1,
        'save_last': True,
        'type': 'CheckpointHook'
    },
    'logger': {
        'interval': 100,
        'type': 'LoggerHook'
    },
    'param_scheduler': {
        'type': 'ParamSchedulerHook'
    },
    'sampler_seed': {
        'type': 'DistSamplerSeedHook'
    },
    'timer': {
        'type': 'IterTimerHook'
    },
    'visualization': {
        'type': 'mmdet.DetVisualizationHook'
    }
}

log_processor = {'by_epoch': True, 'type': 'LogProcessor', 'window_size': 50}
