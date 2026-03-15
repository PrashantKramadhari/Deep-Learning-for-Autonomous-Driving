import torch
import torch.nn.functional as F
from definitions import *
from model_parts import Encoder, get_encoder_channel_counts, ASPP, DecoderDeeplabV3p


class BranchedDeepLabV3Plus(torch.nn.Module):
    def __init__(self, cfg, outputs_desc):
        super().__init__()
        self.outputs_desc = outputs_desc
        ch_out = sum(outputs_desc.values())

        self.encoder = Encoder(
            cfg.model_encoder_name,
            pretrained=cfg.use_pretrained_weights_encoder,
            zero_init_residual=True,
            replace_stride_with_dilation=( cfg.use_dilation_layer2,  cfg.use_dilation_layer3,  cfg.use_dilation_layer4),
        )

        ch_out_encoder_bottleneck, ch_out_encoder_4x = get_encoder_channel_counts(cfg.model_encoder_name)

        self.aspp_depth = ASPP(ch_out_encoder_bottleneck, 256)

        self.aspp_seg = ASPP(ch_out_encoder_bottleneck, 256)


        self.decoder_depth = DecoderDeeplabV3p(256, ch_out_encoder_4x, outputs_desc[MOD_DEPTH])

        self.decoder_seg = DecoderDeeplabV3p(256, ch_out_encoder_4x, outputs_desc[MOD_SEMSEG])


    def forward(self, x):
        input_resolution = (x.shape[2], x.shape[3])

        features = self.encoder(x)

        # Uncomment to see the scales of feature pyramid with their respective number of channels.
        # print(", ".join([f"{k}:{v.shape[1]}" for k, v in features.items()]))

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]

        #deptj
        features_tasks_depth = self.aspp_depth(features_lowest)

        predictions_4x_depth, _ = self.decoder_depth(features_tasks_depth, features[4])

        predictions_1x_depth = F.interpolate(predictions_4x_depth, size=input_resolution, mode='bilinear', align_corners=False)
        predictions_1x_depth = F.interpolate(predictions_4x_depth, size=input_resolution, mode='bilinear', align_corners=False)

        
        #seg
        features_tasks_seg = self.aspp_seg(features_lowest)

        predictions_4x_seg, _ = self.decoder_seg(features_tasks_seg, features[4])


        predictions_1x_semseg = F.interpolate(predictions_4x_seg, size=input_resolution, mode='bilinear', align_corners=False)

        out = {}

        out = {MOD_DEPTH: predictions_1x_depth, MOD_SEMSEG: predictions_1x_semseg}


        return out
