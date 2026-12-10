from __future__ import annotations

import copy
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from dataset import VALID_POSITION_MASK

DEFAULT_CANDIDATES = ("conv3d", "acb", "gab")


def _mask_3d() -> torch.Tensor:
    return torch.from_numpy(VALID_POSITION_MASK).float().view(1, 1, 1, 15, 15)


class ConvBNReLU3d(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int | tuple = 3):
        if isinstance(kernel_size, int):
            padding = kernel_size // 2
        else:
            padding = tuple(k // 2 for k in kernel_size)
        super().__init__(
            nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )


class AnisotropicConvBlock(nn.Module):
    """依次执行径向(1,k,k)、轴向(a,1,1)、逐点投影、BN和ReLU"""

    def __init__(self, channels: int, radial_kernel: int = 3, axial_kernel: int = 5):
        super().__init__()
        self.radial = nn.Conv3d(channels, channels, (1, radial_kernel, radial_kernel),
                                padding=(0, radial_kernel // 2, radial_kernel // 2), bias=True)
        self.axial = nn.Conv3d(channels, channels, (axial_kernel, 1, 1),
                               padding=(axial_kernel // 2, 0, 0), bias=True)
        self.pointwise = nn.Conv3d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm3d(channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.bn(self.pointwise(self.axial(self.radial(x)))))


class GeometryAwareAttentionBlock(nn.Module):
    """四重软对称调制通道注意力和空间—轴向注意力"""

    def __init__(self, channels: int, state_embedding_dim: int = 8, reduction: int = 8, spatial_kernel: int = 7):
        super().__init__()
        hidden = max(8, channels // 4)
        reduced = max(1, channels // reduction)
        self.confidence = nn.Sequential(
            nn.Linear(state_embedding_dim + channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        self.channel_mlp = nn.Sequential(
            nn.Conv3d(channels, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(reduced, channels, 1, bias=False),
        )
        self.spatial_axial = nn.Conv3d(2, 1, spatial_kernel, padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def symmetry_mask(x: torch.Tensor) -> torch.Tensor:
        # 计算与四个方位旋转特征的余弦相似度，并映射到[0,1]。
        rotated = torch.stack([torch.rot90(x, k, dims=(-2, -1)) for k in range(4)], dim=1)
        similarity = F.cosine_similarity(x.unsqueeze(1), rotated, dim=2, eps=1e-8)
        return ((similarity.mean(dim=1, keepdim=False) + 1.0) * 0.5).clamp(0, 1).unsqueeze(1)

    def forward(self, x: torch.Tensor, state_embedding: torch.Tensor) -> torch.Tensor:
        context = F.adaptive_avg_pool3d(x, 1).flatten(1)
        gamma = self.confidence(torch.cat([state_embedding, context], dim=1)).view(-1, 1, 1, 1, 1)
        modulated = x * (1.0 + gamma * self.symmetry_mask(x))
        avg = self.channel_mlp(F.adaptive_avg_pool3d(modulated, 1))
        maximum = self.channel_mlp(F.adaptive_max_pool3d(modulated, 1))
        channel_attention = self.sigmoid(avg + maximum)
        spatial_input = torch.cat([modulated.mean(dim=1, keepdim=True),
                                   modulated.amax(dim=1, keepdim=True)], dim=1)
        spatial_attention = self.sigmoid(self.spatial_axial(spatial_input))
        #注意力由调制特征F'生成，作用于原始输入特征Fin。
        return x * (channel_attention * spatial_attention)


class MixedOperation(nn.Module):
    """根据状态条件，对普通卷积、ACB和GAB执行softmax加权混合"""

    def __init__(self, channels: int, candidates: Sequence[str], state_embedding_dim: int = 8,
                 radial_kernel: int = 3, axial_kernel: int = 5):
        super().__init__()
        self.candidates = tuple(candidates)
        if not self.candidates or any(name not in DEFAULT_CANDIDATES for name in self.candidates):
            raise ValueError(f"Candidates must be a nonempty subset of {DEFAULT_CANDIDATES}")
        operations = {}
        for name in self.candidates:
            if name == "conv3d":
                operations[name] = ConvBNReLU3d(channels, channels, 3)
            elif name == "acb":
                operations[name] = AnisotropicConvBlock(channels, radial_kernel, axial_kernel)
            else:
                operations[name] = GeometryAwareAttentionBlock(channels, state_embedding_dim)
        self.operations = nn.ModuleDict(operations)

    def forward(self, x: torch.Tensor, state_embedding: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        probabilities = F.softmax(logits, dim=-1)
        output = 0
        for index, name in enumerate(self.candidates):
            operation = self.operations[name]
            value = operation(x, state_embedding) if name == "gab" else operation(x)
            weight = probabilities[:, index].view(-1, 1, 1, 1, 1)
            output = output + weight * value
        return output


class ConditionalReactorNAS(nn.Module):
    """权重共享超网络由反应堆状态进行条件调制"""

    def __init__(self, in_channels: int = 5, channels: int = 64, num_cells: int = 8,
                 candidates: Sequence[str] = DEFAULT_CANDIDATES, num_states: int = 3,
                 state_embedding_dim: int = 8, condition_scale: float = 1.0,
                 radial_kernel: int = 3, axial_kernel: int = 5):
        super().__init__()
        self.model_name = "nas"
        self.candidates = tuple(candidates)
        self.num_cells = num_cells
        self.condition_scale = condition_scale
        self.state_embedding_dim = state_embedding_dim
        self.state_embedding = nn.Embedding(num_states, state_embedding_dim)
        self.stem = ConvBNReLU3d(in_channels, channels, 3)
        self.cells = nn.ModuleList([
            MixedOperation(channels, self.candidates, state_embedding_dim, radial_kernel, axial_kernel)
            for _ in range(num_cells)
        ])
        self.head = nn.Conv3d(channels, 1, 1)
        self.alpha = nn.Parameter(torch.zeros(num_cells, len(self.candidates)))
        self.conditioner = nn.Linear(state_embedding_dim, num_cells * len(self.candidates))
        nn.init.zeros_(self.conditioner.bias)
        self.register_buffer("output_mask", _mask_3d(), persistent=False)

    def architecture_logits(self, state: torch.Tensor) -> torch.Tensor:
        embedding = self.state_embedding(state)
        bias = self.condition_scale * self.conditioner(embedding)
        bias = bias.view(-1, self.num_cells, len(self.candidates))
        return self.alpha.unsqueeze(0) + bias

    def architecture_probabilities(self, state: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.architecture_logits(state), dim=-1)

    def weight_parameters(self) -> Iterable[nn.Parameter]:
        architecture_ids = {id(self.alpha), *(id(p) for p in self.conditioner.parameters())}
        return (p for p in self.parameters() if id(p) not in architecture_ids)

    def architecture_parameters(self) -> Iterable[nn.Parameter]:
        return [self.alpha, *self.conditioner.parameters()]

    def set_architecture_trainable(self, trainable: bool):
        for parameter in self.architecture_parameters():
            parameter.requires_grad_(trainable)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        embedding = self.state_embedding(state)
        logits = self.architecture_logits(state)
        x = self.stem(x)
        for index, cell in enumerate(self.cells):
            x = cell(x, embedding, logits[:, index])
        return self.head(x) * self.output_mask

    def selected_operations(self, state: int | torch.Tensor) -> tuple[list[str], torch.Tensor]:
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.long, device=self.alpha.device)
        state = state.reshape(1).to(self.alpha.device)
        probabilities = self.architecture_probabilities(state)[0].detach().cpu()
        indices = probabilities.argmax(dim=-1)
        return [self.candidates[int(i)] for i in indices], probabilities

    def export_discrete(self, state: int) -> "DiscreteReactorNAS":
        names, probabilities = self.selected_operations(state)
        operations = [copy.deepcopy(cell.operations[name]) for cell, name in zip(self.cells, names)]
        model = DiscreteReactorNAS(
            copy.deepcopy(self.stem), operations, copy.deepcopy(self.head),
            copy.deepcopy(self.state_embedding), names,
        )
        model.selected_probabilities = probabilities
        return model


class DiscreteReactorNAS(nn.Module):

    def __init__(self, stem: nn.Module, operations: Sequence[nn.Module], head: nn.Module,
                 state_embedding: nn.Embedding, operation_names: Sequence[str]):
        super().__init__()
        self.model_name = "discrete_nas"
        self.stem = stem
        self.operations = nn.ModuleList(operations)
        self.head = head
        self.state_embedding = state_embedding
        self.operation_names = tuple(operation_names)
        self.register_buffer("output_mask", _mask_3d(), persistent=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        embedding = self.state_embedding(state)
        x = self.stem(x)
        for name, operation in zip(self.operation_names, self.operations):
            x = operation(x, embedding) if name == "gab" else operation(x)
        return self.head(x) * self.output_mask


class StaticReactorModel(nn.Module):
    def __init__(self, backbone: nn.Module, add_state_channel: bool = True):
        super().__init__()
        self.backbone = backbone
        self.add_state_channel = add_state_channel
        self.register_buffer("output_mask", _mask_3d(), persistent=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if self.add_state_channel:
            condition = state.float().div(2.0).view(-1, 1, 1, 1, 1).expand(-1, 1, x.shape[2], 15, 15)
            x = torch.cat([x, condition], dim=1)
        return self.backbone(x) * self.output_mask


class TwoDimensionalAdapter(nn.Module):
    """在相互独立的轴向切片上计算"""
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, depth, height, width = x.shape
        slices = x.permute(0, 2, 1, 3, 4).reshape(batch * depth, channels, height, width)
        prediction = self.backbone(slices)
        return prediction.reshape(batch, depth, 1, height, width).permute(0, 2, 1, 3, 4)


class ExternalReactorModel(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        input_dimension: int = 3,
        condition_mode: str = "channel",
        output_adapter: Callable[[Any], torch.Tensor] | None = None,
        apply_output_mask: bool = True,
    ):
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("外部模型必须是torch.nn.Module的实例")
        if input_dimension not in (2, 3):
            raise ValueError("input_dimension只能取2或3")
        if condition_mode not in ("channel", "argument", "none"):
            raise ValueError("condition_mode只能取channel、argument或none")
        self.external_model = model
        self.input_dimension = input_dimension
        self.condition_mode = condition_mode
        self.output_adapter = output_adapter
        self.apply_output_mask = apply_output_mask
        self.model_name = "external"
        self.register_buffer("output_mask", _mask_3d(), persistent=False)

    def _call_external(self, x: torch.Tensor, state: torch.Tensor):
        if self.condition_mode == "argument":
            output = self.external_model(x, state)
        else:
            output = self.external_model(x)
        if self.output_adapter is not None:
            output = self.output_adapter(output)
        if not isinstance(output, torch.Tensor):
            raise TypeError("外部模型或其output_adapter必须返回torch.Tensor")
        return output

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"外部模型适配器要求五维输入，实际形状为{tuple(x.shape)}")
        state = state.reshape(-1)
        if state.shape[0] != x.shape[0]:
            raise ValueError("状态张量的批量大小必须与输入一致")
        if self.condition_mode == "channel":
            condition = state.float().div(2.0).view(-1, 1, 1, 1, 1).expand(
                -1, 1, x.shape[2], x.shape[3], x.shape[4]
            )
            x = torch.cat([x, condition], dim=1)

        if self.input_dimension == 2:
            batch, channels, depth, height, width = x.shape
            slices = x.permute(0, 2, 1, 3, 4).reshape(batch * depth, channels, height, width)
            slice_state = state[:, None].expand(batch, depth).reshape(-1)
            output = self._call_external(slices, slice_state)
            if output.ndim == 3:
                output = output.unsqueeze(1)
            expected = (batch * depth, 1, height, width)
            if tuple(output.shape) != expected:
                raise ValueError(
                    "二维外部模型经输出转换后应具有形状"
                    f"{expected}，实际为{tuple(output.shape)}"
                )
            prediction = output.reshape(batch, depth, 1, height, width).permute(0, 2, 1, 3, 4)
        else:
            output = self._call_external(x, state)
            if output.ndim == 4:
                output = output.unsqueeze(1)
            expected = (x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4])
            if tuple(output.shape) != expected:
                raise ValueError(
                    "三维外部模型经输出转换后应具有形状"
                    f"{expected}，实际为{tuple(output.shape)}"
                )
            prediction = output
        return prediction * self.output_mask if self.apply_output_mask else prediction


def conv2d_bn_relu(in_channels: int, out_channels: int, kernel_size: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


def conv3d_bn_relu(in_channels: int, out_channels: int, kernel_size: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
                         nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))


class ResidualBlock2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(conv2d_bn_relu(channels, channels), nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(channels))

    def forward(self, x):
        return F.relu(x + self.block(x), inplace=True)


class ResidualBlock3d(nn.Module):
    def __init__(self, channels: int, bottleneck: bool = False):
        super().__init__()
        if bottleneck:
            hidden = max(channels // 4, 4)
            self.block = nn.Sequential(conv3d_bn_relu(channels, hidden, 1), conv3d_bn_relu(hidden, hidden, 3),
                                       nn.Conv3d(hidden, channels, 1, bias=False), nn.BatchNorm3d(channels))
        else:
            self.block = nn.Sequential(conv3d_bn_relu(channels, channels), nn.Conv3d(channels, channels, 3, padding=1, bias=False),
                                       nn.BatchNorm3d(channels))

    def forward(self, x):
        return F.relu(x + self.block(x), inplace=True)


class InceptionResNet2dBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        reduced = max(channels // 4, 4)
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, reduced, 1),
            nn.Sequential(nn.Conv2d(channels, reduced, 1), nn.ReLU(inplace=True),
                          nn.Conv2d(reduced, reduced, 3, padding=1)),
            nn.Sequential(nn.Conv2d(channels, reduced, 1), nn.ReLU(inplace=True),
                          nn.Conv2d(reduced, reduced, 5, padding=2)),
        ])
        self.project = nn.Conv2d(reduced * 3, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        mixed = torch.cat([branch(x) for branch in self.branches], dim=1)
        return F.relu(x + self.bn(self.project(mixed)), inplace=True)


class UNet2dBackbone(nn.Module):
    def __init__(self, in_channels: int, width: int):
        super().__init__()
        self.enc1 = nn.Sequential(conv2d_bn_relu(in_channels, width), conv2d_bn_relu(width, width))
        self.enc2 = nn.Sequential(conv2d_bn_relu(width, width * 2), conv2d_bn_relu(width * 2, width * 2))
        self.bottleneck = nn.Sequential(conv2d_bn_relu(width * 2, width * 4), conv2d_bn_relu(width * 4, width * 4))
        self.dec = nn.Sequential(conv2d_bn_relu(width * 6, width * 2), conv2d_bn_relu(width * 2, width))
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        b = self.bottleneck(F.max_pool2d(e2, 2))
        up = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec(torch.cat([up, e2], dim=1))
        up = F.interpolate(d, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(up + e1[:, :up.shape[1]] if up.shape[1] == e1.shape[1] else up)


class UNet3dBackbone(nn.Module):
    def __init__(self, in_channels: int, width: int, residual: bool = False):
        super().__init__()
        self.enc1 = nn.Sequential(conv3d_bn_relu(in_channels, width), conv3d_bn_relu(width, width))
        self.enc2 = nn.Sequential(conv3d_bn_relu(width, width * 2), conv3d_bn_relu(width * 2, width * 2))
        self.bottleneck = nn.Sequential(conv3d_bn_relu(width * 2, width * 4), conv3d_bn_relu(width * 4, width * 4))
        self.dec2 = nn.Sequential(conv3d_bn_relu(width * 6, width * 2), conv3d_bn_relu(width * 2, width * 2))
        self.dec1 = nn.Sequential(conv3d_bn_relu(width * 3, width), conv3d_bn_relu(width, width))
        self.head = nn.Conv3d(width, 1, 1)
        self.residual = residual

    @staticmethod
    def _pool(x):
        return F.max_pool3d(x, kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self._pool(e1))
        b = self.bottleneck(self._pool(e2))
        up2 = F.interpolate(b, size=e2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([up2, e2], dim=1))
        up1 = F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([up1, e1], dim=1))
        return self.head(d1) + (x[:, :1] if self.residual else 0)


class DenseBlock3d(nn.Module):
    def __init__(self, in_channels: int, layers: int, growth: int):
        super().__init__()
        self.layers = nn.ModuleList()
        channels = in_channels
        for _ in range(layers):
            self.layers.append(conv3d_bn_relu(channels, growth))
            channels += growth
        self.out_channels = channels

    def forward(self, x):
        for layer in self.layers:
            x = torch.cat([x, layer(x)], dim=1)
        return x


class DenseNet3dBackbone(nn.Module):
    def __init__(self, in_channels: int, width: int, growth: int = 12, layers: int = 4):
        super().__init__()
        self.stem = conv3d_bn_relu(in_channels, width)
        self.block1 = DenseBlock3d(width, layers, growth)
        self.transition = conv3d_bn_relu(self.block1.out_channels, width * 2, 1)
        self.block2 = DenseBlock3d(width * 2, layers, growth)
        self.head = nn.Conv3d(self.block2.out_channels, 1, 1)

    def forward(self, x):
        return self.head(self.block2(self.transition(self.block1(self.stem(x)))))


class SqueezeExcite3d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(channels, hidden, 1), nn.SiLU(inplace=True),
                                 nn.Conv3d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.mlp(x)


class MBConv3d(nn.Module):
    def __init__(self, channels: int, expansion: int = 4):
        super().__init__()
        hidden = channels * expansion
        self.expand = conv3d_bn_relu(channels, hidden, 1)
        self.depthwise = nn.Sequential(nn.Conv3d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
                                       nn.BatchNorm3d(hidden), nn.SiLU(inplace=True))
        self.se = SqueezeExcite3d(hidden)
        self.project = nn.Sequential(nn.Conv3d(hidden, channels, 1, bias=False), nn.BatchNorm3d(channels))

    def forward(self, x):
        return x + self.project(self.se(self.depthwise(self.expand(x))))


class EfficientNet3dBackbone(nn.Module):
    def __init__(self, in_channels: int, width: int, blocks: int = 4):
        super().__init__()
        self.stem = conv3d_bn_relu(in_channels, width)
        self.blocks = nn.Sequential(*[MBConv3d(width) for _ in range(blocks)])
        self.head = nn.Conv3d(width, 1, 1)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class ResNetBackbone(nn.Module):
    def __init__(self, in_channels: int, width: int, blocks: int, dimension: int = 3, bottleneck: bool = False):
        super().__init__()
        if dimension == 2:
            self.stem = conv2d_bn_relu(in_channels, width)
            self.blocks = nn.Sequential(*[ResidualBlock2d(width) for _ in range(blocks)])
            self.head = nn.Conv2d(width, 1, 1)
        else:
            self.stem = conv3d_bn_relu(in_channels, width)
            self.blocks = nn.Sequential(*[ResidualBlock3d(width, bottleneck) for _ in range(blocks)])
            self.head = nn.Conv3d(width, 1, 1)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class VGGBackbone(nn.Module):
    def __init__(self, in_channels: int, width: int):
        super().__init__()
        self.features = nn.Sequential(
            conv2d_bn_relu(in_channels, width), conv2d_bn_relu(width, width),
            conv2d_bn_relu(width, width * 2), conv2d_bn_relu(width * 2, width * 2),
            conv2d_bn_relu(width * 2, width * 2), conv2d_bn_relu(width * 2, width),
        )
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        return self.head(self.features(x))


class InceptionResNetBackbone(nn.Module):
    def __init__(self, in_channels: int, width: int, blocks: int = 3):
        super().__init__()
        self.stem = conv2d_bn_relu(in_channels, width)
        self.blocks = nn.Sequential(*[InceptionResNet2dBlock(width) for _ in range(blocks)])
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


MODEL_DISPLAY_NAMES = {
    "vggnet": "VGG-Net",
    "resnet": "ResNet",
    "inception_resnet": "Inception-ResNet",
    "unet": "U-Net",
    "cnn_3d": "3D-CNN",
    "unet_3d": "3D U-Net",
    "resnet18_3d": "3D ResNet-18",
    "resnet34_3d": "3D ResNet-34",
    "resnet50_3d": "3D ResNet-50",
    "vnet": "V-Net",
    "densenet_3d": "3D DenseNet",
    "efficientnet_3d": "3D EfficientNet",
    "nas": "Ours",
}
STATIC_MODEL_NAMES = tuple(name for name in MODEL_DISPLAY_NAMES if name != "nas")
ALL_MODEL_NAMES = tuple(MODEL_DISPLAY_NAMES)

_EXTERNAL_MODEL_REGISTRY: dict[str, dict[str, Any]] = {}


def register_external_model(
    name: str,
    factory: Callable[..., nn.Module],
    *,
    display_name: str | None = None,
    input_dimension: int = 3,
    condition_mode: str = "channel",
    output_adapter: Callable[[Any], torch.Tensor] | None = None,
    apply_output_mask: bool = True,
    factory_kwargs: Mapping[str, Any] | None = None,
    replace: bool = False,
):
    """注册外部模型"""
    key = name.strip().lower()
    if not key:
        raise ValueError("外部模型名称不能为空")
    if not callable(factory):
        raise TypeError("factory必须是可调用对象")
    if key in MODEL_DISPLAY_NAMES and (key not in _EXTERNAL_MODEL_REGISTRY or not replace):
        raise ValueError(f"模型名称{key!r}已存在；如需覆盖外部注册，请显式设置replace=True")
    if key in _EXTERNAL_MODEL_REGISTRY and not replace:
        raise ValueError(f"外部模型{key!r}已经注册")
    # 提前复用适配器的参数检查，避免注册后构建时才暴露配置错误。
    if input_dimension not in (2, 3):
        raise ValueError("input_dimension只能取2或3")
    if condition_mode not in ("channel", "argument", "none"):
        raise ValueError("condition_mode只能取channel、argument或none")
    _EXTERNAL_MODEL_REGISTRY[key] = {
        "factory": factory,
        "input_dimension": input_dimension,
        "condition_mode": condition_mode,
        "output_adapter": output_adapter,
        "apply_output_mask": apply_output_mask,
        "factory_kwargs": dict(factory_kwargs or {}),
    }
    MODEL_DISPLAY_NAMES[key] = display_name or name


def available_model_names() -> tuple[str, ...]:
    """返回内部模型和当前进程已注册外部模型的全部名称"""
    return tuple(MODEL_DISPLAY_NAMES)


def build_model(
    name: str,
    in_channels: int = 5,
    width: int = 32,
    channels: int = 64,
    num_cells: int = 8,
    candidate_ops: Sequence[str] = DEFAULT_CANDIDATES,
    state_embedding_dim: int = 8,
    add_state_channel: bool = True,
    radial_kernel: int = 3,
    axial_kernel: int = 5,
) -> nn.Module:
    name = name.lower()
    if name in _EXTERNAL_MODEL_REGISTRY:
        spec = _EXTERNAL_MODEL_REGISTRY[name]
        external_channels = in_channels + int(spec["condition_mode"] == "channel")
        external = spec["factory"](in_channels=external_channels, **spec["factory_kwargs"])
        model = ExternalReactorModel(
            external,
            input_dimension=spec["input_dimension"],
            condition_mode=spec["condition_mode"],
            output_adapter=spec["output_adapter"],
            apply_output_mask=spec["apply_output_mask"],
        )
        model.model_name = name
        return model

    static_channels = in_channels + int(add_state_channel)
    if name == "nas":
        return ConditionalReactorNAS(in_channels, channels, num_cells, candidate_ops,
                                     state_embedding_dim=state_embedding_dim,
                                     radial_kernel=radial_kernel, axial_kernel=axial_kernel)
    if name == "vggnet":
        backbone = TwoDimensionalAdapter(VGGBackbone(static_channels, width))
    elif name == "resnet":
        backbone = TwoDimensionalAdapter(ResNetBackbone(static_channels, width, blocks=6, dimension=2))
    elif name == "inception_resnet":
        backbone = TwoDimensionalAdapter(InceptionResNetBackbone(static_channels, width))
    elif name == "unet":
        backbone = TwoDimensionalAdapter(UNet2dBackbone(static_channels, width))
    elif name == "cnn_3d":
        backbone = nn.Sequential(
            conv3d_bn_relu(static_channels, width), conv3d_bn_relu(width, width),
            conv3d_bn_relu(width, width * 2), conv3d_bn_relu(width * 2, width * 2),
            conv3d_bn_relu(width * 2, width), nn.Conv3d(width, 1, 1),
        )
    elif name == "unet_3d":
        backbone = UNet3dBackbone(static_channels, width)
    elif name == "vnet":
        backbone = UNet3dBackbone(static_channels, width, residual=True)
    elif name == "resnet18_3d":
        backbone = ResNetBackbone(static_channels, width, blocks=8, dimension=3)
    elif name == "resnet34_3d":
        backbone = ResNetBackbone(static_channels, width, blocks=16, dimension=3)
    elif name == "resnet50_3d":
        backbone = ResNetBackbone(static_channels, width, blocks=16, dimension=3, bottleneck=True)
    elif name == "densenet_3d":
        backbone = DenseNet3dBackbone(static_channels, width)
    elif name == "efficientnet_3d":
        backbone = EfficientNet3dBackbone(static_channels, width)
    else:
        raise ValueError(f"未知模型{name!r}；可选模型为{available_model_names()}")
    model = StaticReactorModel(backbone, add_state_channel)
    model.model_name = name
    return model


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "total": int(sum(p.numel() for p in model.parameters())),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }
