#channel ablation for cnn+gru model

#imports
from collections.abc import Sequence
import torch
from omegaconf import DictConfig
from emg2qwerty.cnn_rnn import TDSConvGRUCTCModule

#set constant channels
ELECTRODE_CHANNELS = 16

#inherit class from cnn+gru model
class ChannelAblationCNNGRU(TDSConvGRUCTCModule):
    #override setup 
    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        gru_hidden: int = 256,
        gru_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.0,
        #need to add keep channels to determine which electrode positions to keep
        #default is to keep all channels
        keep_channels: Sequence[int] = tuple(range(ELECTRODE_CHANNELS)),
    ) -> None:
        #build cnn+gru model with exactly the same settings from initial runs
        super().__init__(
            in_features, mlp_features, block_channels, kernel_width,
            optimizer, lr_scheduler, decoder,
            gru_hidden, gru_layers, bidirectional, dropout,
        )

        #1 = keep electrode ; 0 = hide it
        #same channels on both wrists
        #mask is up to elctrode channels and the electrode that is kept is set w a 1 in that position in array
        mask = torch.zeros(ELECTRODE_CHANNELS)
        mask[list(keep_channels)] = 1.0
        #a buffer is saved in the checkpoint so the test run uses the same mask
        #reshape mask to align w inputs
        self.register_buffer("channel_mask", mask.view(1, 1, 1, ELECTRODE_CHANNELS, 1))
    #override forward pass
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        #zero hidden channels then run normal cnn+gru forward pass
        #inputs * self.channel_mask multiplies element by element
        #hidden channels become 0 and kept channels stay the same
        #super().forward(...) passes the masked data into model
        return super().forward(inputs * self.channel_mask)