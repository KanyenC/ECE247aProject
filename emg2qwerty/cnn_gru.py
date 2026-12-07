from collections.abc import Sequence

import torch
from omegaconf import DictConfig
from torch import nn

from emg2qwerty.charset import charset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.modules import TDSConvEncoder


class TDSConvGRUEncoder(nn.Module):
  'TDS conv encoder (CNN) and then followed by GRU (RNN)'

  def __init__(
    self,
    num_features: int,
    block_channels: Sequence[int],
    kernel_width: int,
    gru_hidden: int = 256,
    gru_layers: int = 1,
    bidirectional: bool = True,
    dropout: float = 0.0,
  ) -> None:
    super().__init__()
    self.tds = TDSConvEncoder(num_features, block_channels, kernel_width)
    self.gru = nn.GRU(num_features, gru_hidden, num_layers=gru_layers,
                      bidirectional=bidirectional,
                      dropout=dropout if gru_layers>1 else 0.0)
    self.out_features = gru_hidden * (2 if bidirectional else 1)

  #forward pass of network, pass through TDS then through GRU
  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    x = self.tds(inputs)
  #Output is (T', N, num_features); T' = otuput seq length, #N batch size
    x, _ = self.gru(x) #(T', N, out_features)
    return x

class TDSConvGRUCTCModule(TDSConvCTCModule):
  'Baseline but now with GRU added after TDS conv encoder'

  def __init__(
      self,
      in_features:int,
      mlp_features: Sequence[int],
      block_channels: Sequence[int],
      kernel_width: int,
      optimizer: DictConfig,
      lr_scheduler: DictConfig,
      decoder: DictConfig,
      gru_hidden: int = 256,
      gru_layers: int = 1,
      bidirectional: bool = True,
      dropout: float = 0.0
  ) -> None:
    #build the original baseline moswl
    super().__init__(
      in_features, mlp_features, block_channels, 
      kernel_width, optimizer, lr_scheduler, decoder,
      )
    #create the cnn+gru encoder with a matching output layer
    num_features = self.NUM_BANDS * mlp_features[-1]
    encoder = TDSConvGRUEncoder(
      num_features, block_channels, kernel_width,
      gru_hidden, gru_layers, bidirectional, dropout,
    )
    #replace original encoder
    self.model[3] = encoder
    #replace the output layer
    self.model[4] = nn.Linear(encoder.out_features, charset().num_classes)
