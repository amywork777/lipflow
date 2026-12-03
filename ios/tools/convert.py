"""Export encoder+CTC only. Personalization is merged on Mac before conversion."""
import argparse, json, sys, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import coremltools as ct
from lipflow.vsr import LipReader
# ESPnet's relative-position shift uses view_as; lower it to an equivalent dynamic reshape.
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
@register_torch_op
def view_as(context, node):
    x, other = _get_inputs(context, node)
    context.add(mb.reshape(x=x, shape=mb.shape(x=other), name=node.name))

class VisualCTC(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder, self.ctc = model.encoder, model.ctc.ctc_lo
    def forward(self, video):
        x, _ = self.encoder(video, None)
        return self.ctc(x)

def load(personal=None):
    reader = LipReader(device='cpu', use_lm=False, personal=False)
    if personal:
        state = torch.load(personal, map_location='cpu', weights_only=True)
        allowed = ('encoder.frontend.', 'encoder.embed.', 'encoder.encoders.0.')
        if not state or any(not k.startswith(allowed) for k in state):
            raise ValueError('Expected Mac train_vsr export, not an arbitrary checkpoint')
        reader.model.load_state_dict(state, strict=False)
    return reader, VisualCTC(reader.model).eval()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--personal')
    p.add_argument('--precision', choices=['fp16', 'int8', 'palette4'], default='int8')
    p.add_argument('--output', default='ios/Lipflow/Resources/VisualCTC.mlpackage')
    args = p.parse_args()
    torch.set_num_threads(4)
    reader, model = load(args.personal)
    example = torch.zeros(1, 1, 50, 88, 88)
    # Here time2=2*time1-1, so time2//2+1 equals time1 exactly.
    # Avoid dynamic floor_divide: Simulator's Espresso backend rounds it differently.
    def relative_shift(self, x):
        b, h, t, r = x.shape
        padded = torch.cat([torch.zeros_like(x[:, :, :, :1]), x], dim=-1)
        shifted = padded.reshape(b, h, r+1, t)[:, :, 1:].reshape(b, h, t, r)
        return shifted[:, :, :, :t]
    from espnet.nets.pytorch_backend.transformer.attention import RelPositionMultiHeadedAttention
    for module in model.modules():
        if isinstance(module, RelPositionMultiHeadedAttention):
            assert not module.zero_triu
            module.rel_shift = types.MethodType(relative_shift, module)
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
    converted = ct.convert(traced, inputs=[ct.TensorType(name='video', shape=(1,1,ct.RangeDim(10,250,default=50),88,88))], outputs=[ct.TensorType(name='logits')], minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT16)
    config = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', weight_threshold=512))
    if args.precision == 'fp16':
        quantized = converted
    elif args.precision == 'palette4':
        config = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpPalettizerConfig(nbits=4, mode='kmeans', weight_threshold=512))
        quantized = ct.optimize.coreml.palettize_weights(converted, config=config)
    else:
        quantized = ct.optimize.coreml.linear_quantize_weights(converted, config=config)
    quantized.user_defined_metadata['lipflow.format'] = 'visual-ctc-v1'
    quantized.user_defined_metadata['lipflow.personalized'] = str(bool(args.personal)).lower()
    quantized.save(args.output)
    Path('ios/Lipflow/Resources/tokens.json').write_text(json.dumps(reader.token_list))
    size = sum(x.stat().st_size for x in Path(args.output).rglob('*') if x.is_file())
    print(json.dumps({'model_bytes': size, 'parameters': sum(p.numel() for p in model.parameters())}))
