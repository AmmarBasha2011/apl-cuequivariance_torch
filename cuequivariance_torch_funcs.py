"""مولّد تلقائياً — مكتبة cuequivariance_torch لـ APL.

مكتبة cuequivariance_torch للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية cuequivariance_torch، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

CUEQUIVARIANCE_TORCH_FUNCS = {
    "كويكويفاريانك_تورتش_بينتشماركينج_ميسور_كلوك_تيكس": "cuequivariance_torch.benchmarking.measure_clock_ticks",
    "كويكويفاريانك_تورتش_ريجيستير_تينسورت_بلوجينس": "cuequivariance_torch.register_tensorrt_plugins",
    "كويكويفاريانك_تورتش_ليرس_باتشنورم_باتش_نورم": "cuequivariance_torch.layers.batchnorm.BatchNorm",
    "كويكويفاريانك_تورتش_ليرس_باتشنورم_باتش_نورم_فوروارد": "cuequivariance_torch.layers.batchnorm.BatchNorm.forward",
    "كويكويفاريانك_تورتش_ليرس_باتشنورم_باتش_نورم_يكسترا_ريبر": "cuequivariance_torch.layers.batchnorm.BatchNorm.extra_repr",
    "كويكويفاريانك_تورتش_ليرس_تب_كونف_فولي_كونيكتيد_برودكاست": "cuequivariance_torch.layers.tp_conv_fully_connected.broadcast",
    "كويكويفاريانك_تورتش_ليرس_تب_كونف_فولي_كونيكتيد_سكاتير_ريدوك": "cuequivariance_torch.layers.tp_conv_fully_connected.scatter_reduce",
    "كويكويفاريانك_تورتش_ليرس_تب_كونف_فولي_كونيكتيد_فولي_كونيكتيد_تينسور_ضرب_كونف": "cuequivariance_torch.layers.tp_conv_fully_connected.FullyConnectedTensorProductConv",
    "كويكويفاريانك_تورتش_ليرس_تب_كونف_فولي_كونيكتيد_فولي_كونيكتيد_تينسور_ضرب_كونف_فوروارد": "cuequivariance_torch.layers.tp_conv_fully_connected.FullyConnectedTensorProductConv.forward",
    "كويكويفاريانك_تورتش_ونكس_كوستوم_ترجمة_تابل": "cuequivariance_torch.onnx_custom_translation_table",
}

CUEQUIVARIANCE_TORCH_CONSTS = {
}

IMPORT_MODULES = ['cuequivariance_torch', 'cuequivariance_torch.benchmarking', 'cuequivariance_torch.layers.batchnorm', 'cuequivariance_torch.layers.tp_conv_fully_connected']
IMPORT_CHECK = r"(?<![\w.])(?:cuequivariance_torch)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

CUEQUIVARIANCE_TORCH_HELP = [
    "# cuequivariance_torch - مكتبة cuequivariance_torch للغة APL",
]

_CUEQUIVARIANCE_TORCH_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _cuequivariance_torch_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in CUEQUIVARIANCE_TORCH_CONSTS:
        return CUEQUIVARIANCE_TORCH_CONSTS[word]
    if word in CUEQUIVARIANCE_TORCH_FUNCS:
        return CUEQUIVARIANCE_TORCH_FUNCS[word] + (open_paren or "")
    return match.group(0)


def CUEQUIVARIANCE_TORCH_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _CUEQUIVARIANCE_TORCH_TOKEN.sub(_cuequivariance_torch_replace, text)
