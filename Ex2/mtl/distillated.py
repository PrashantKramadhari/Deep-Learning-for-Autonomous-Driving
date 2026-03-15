import torch
import torch.nn.functional as F
from definitions import *

from model_parts import Encoder, get_encoder_channel_counts, ASPP, DecoderDeeplabV3p, SelfAttention,DecoderDeeplabV3p_distilated


class DistDeepLabV3Plus(torch.nn.Module):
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

        self.aspp_semseg = ASPP(ch_out_encoder_bottleneck, 256)


        # 48 output channels was taken from the paper on page 8.
        # 32 output channels is also a possibility
        skip_4x_out_ch = 48
        features_4x_ch = 256 + skip_4x_out_ch

        #depth
        self.decoder_depth_1 = DecoderDeeplabV3p(256, ch_out_encoder_4x, outputs_desc[MOD_DEPTH])

        self.decoder_depth_2 = DecoderDeeplabV3p_distilated(
            features_4x_ch, outputs_desc[MOD_DEPTH]
        )

        #seg
        self.decoder_semseg_1 = DecoderDeeplabV3p(256, ch_out_encoder_4x, outputs_desc[MOD_SEMSEG])

        self.decoder_semseg_2 =  DecoderDeeplabV3p_distilated(features_4x_ch, outputs_desc[MOD_SEMSEG])


            # Self Attention Layers
        self.sa_depth = SelfAttention(features_4x_ch, features_4x_ch)
        self.sa_semseg = SelfAttention(features_4x_ch, features_4x_ch)

    def forward(self, x):
        input_resolution = (x.shape[2], x.shape[3])

        features = self.encoder(x)

        # Uncomment to see the scales of feature pyramid with their respective number of channels.
        # print(", ".join([f"{k}:{v.shape[1]}" for k, v in features.items()]))

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]

        #depth
        features_tasks_depth = self.aspp_depth(features_lowest)
        predictions_4x_depth, features_4x_depth = self.decoder_depth_1(features_tasks_depth, features[4])
        depth_sa = self.sa_depth(features_4x_depth)


          # sematinc segmentation
        features_semseg = self.aspp_semseg(features_lowest)
        predictions_4x_semseg, features_4x_semseg = self.decoder_semseg_1(features_semseg, features[4])
        semseg_sa = self.sa_semseg(features_4x_semseg)

           # Distilation
        out_depth = self.decoder_depth_2(features_4x_depth + semseg_sa)
        out_semseg = self.decoder_semseg_2(features_4x_semseg + depth_sa)


        predictions_1x_depth = F.interpolate(predictions_4x_depth, size=input_resolution, mode='bilinear', align_corners=False)
        predictions_1x_semseg = F.interpolate(predictions_4x_semseg, size=input_resolution, mode='bilinear', align_corners=False)

        out_depth_upscaled = F.interpolate(
            out_depth,
            size=input_resolution,
            mode="bilinear",
            align_corners=False,
        )

        out_semseg_upscaled = F.interpolate(
            out_semseg,
            size=input_resolution,
            mode="bilinear",
            align_corners=False,
        )

        out = {}

        out = {
            MOD_DEPTH: [predictions_1x_depth, out_depth_upscaled],
            MOD_SEMSEG: [predictions_1x_semseg, out_semseg_upscaled],
        }


        return out
