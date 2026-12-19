"""窗口选择的数据集快照；每份数据拥有独立词表、划分与 Token 缓存。"""
import contextlib
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import config as C
from gui_common import atomic_json, filename, inside, read_json

DATASETS_ROOT = C.ROOT / 'data' / 'datasets'
LEGACY_LABEL = '原有数据缓存（旧项目语料）'


def safe_name(value, default='中文模型', maximum=24):
    value = str(value or '').strip() or default
    if len(value)>maximum:
        raise ValueError(f'名称最多 {maximum} 个字符')
    filename(value+'.txt')
    return value


def dataset_folder(value):
    if value in (None,'','legacy'):
        return None
    candidate = Path(value)
    if not candidate.is_absolute():candidate = DATASETS_ROOT/candidate
    return inside(candidate/'dataset.json',DATASETS_ROOT,{'.json'}).parent


def dataset_info(value):
    folder = dataset_folder(value)
    if folder is None:
        cache = read_json(C.ROOT/'data'/'cache'/'meta.json',{})
        split = read_json(C.ROOT/'data'/'clean'/'split_meta.json',{})
        files = [dict(name=p[0],sha256=p[1]) for p in split.get('signature',{}).get('files',[])]
        return dict(id='legacy',name=LEGACY_LABEL,path=None,ready=bool(cache),cache=cache,files=files,task='pretrain')
    info = read_json(folder/'dataset.json')
    if not isinstance(info,dict) or info.get('id')!=folder.name or not info.get('files'):
        raise ValueError('数据集清单不完整')
    info = dict(info,path=str(folder))
    info.setdefault('task', 'pretrain')
    cache = read_json(folder/'cache'/'meta.json',{})
    info.update(cache=cache,ready=bool(cache) and (folder/'tokenizer.json').is_file())
    return info


def dataset_catalog():
    result = [dataset_info(None)]
    if DATASETS_ROOT.exists():
        for path in sorted(DATASETS_ROOT.glob('*/dataset.json'),key=lambda p:p.stat().st_mtime,reverse=True):
            if path.parent.name.startswith('.'):
                continue
            try:result.append(dataset_info(path.parent))
            except (ValueError,OSError):continue
    return result


def create_snapshot(files, name, *, sft_tokenizer=None, max_length=None, seed=None):
    """预训练取自资料列表，问答微调直接复制文件选择器选中的文件。调用者持锁。"""
    from prepare_data import sha256_file
    if not files:
        raise ValueError('请选择要导入的资料文件')
    is_sft = sft_tokenizer is not None
    name = safe_name(name, default='问答集' if is_sft else '自选语料')
    if is_sft:
        candidates = [Path(p).resolve(strict=True) for p in files]
        if any(not p.is_file() for p in candidates):
            raise ValueError('请选择普通问答文件')
        if len({filename(p.name).casefold() for p in candidates}) != len(candidates):
            raise ValueError('问答文件重名，请先改名')
    else:
        candidates = sorted({inside(p,C.ROOT/'data'/'raw',{'.txt','.jsonl'}) for p in files})
    DATASETS_ROOT.mkdir(parents=True,exist_ok=True)
    identifier = name+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    destination = DATASETS_ROOT/identifier
    with tempfile.TemporaryDirectory(prefix='.building_',dir=DATASETS_ROOT) as directory:
        temporary = Path(directory)/'snapshot'
        temporary.mkdir()
        records = []
        for source in candidates:
            relative = Path(source.name) if is_sft else source.relative_to(C.ROOT/'data'/'raw')
            target = temporary/'raw'/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            before = sha256_file(source)
            shutil.copy2(source,target)
            if sha256_file(target)!=before or sha256_file(source)!=before:
                raise ValueError('资料在复制期间发生改变，请重新选择并创建数据集')
            records.append(dict(name=str(relative),sha256=before,size=target.stat().st_size))
        if is_sft:
            from sft import build_cache
            shutil.copyfile(sft_tokenizer, temporary / 'tokenizer.json')
            build_cache(temporary, sorted((temporary / 'raw').iterdir()), max_length, seed=seed)
        atomic_json(temporary/'dataset.json',dict(id=identifier,name=name,created=time.time(),files=records,
                                                 task='sft' if is_sft else 'pretrain'))
        if not temporary.resolve().is_relative_to(DATASETS_ROOT.resolve()) or not destination.resolve().is_relative_to(DATASETS_ROOT.resolve()):
            raise ValueError('数据集目录越界')
        temporary.rename(destination)
    return dataset_info(destination)


@contextlib.contextmanager
def dataset_context(value):
    """仅用于独立任务进程/持锁的短校验；退出时恢复路径，不写配置源码。"""
    folder = dataset_folder(value)
    keys = ('DATA_DIR','RAW_DIR','CLEAN_DIR','CACHE_DIR','TOKENIZER_PATH','ALLOW_CREATE_DEMO')
    original = {key:getattr(C,key) for key in keys}
    try:
        if folder is not None:
            dataset_info(folder)
            C.DATA_DIR,C.RAW_DIR,C.CLEAN_DIR,C.CACHE_DIR = folder,folder/'raw',folder/'clean',folder/'cache'
            C.TOKENIZER_PATH = folder/'tokenizer.json'
            C.ALLOW_CREATE_DEMO = False
        yield
    finally:
        for key,value in original.items():setattr(C,key,value)


def checkpoint_dataset(info):
    tag = info.get('gui_experiment') or {}
    return dataset_folder(tag.get('dataset_id'))


def checkpoint_file(experiment,kind,default):
    """读取新实验的命名文件；兼容原来的 latest.pt / best.pt。"""
    metadata = read_json(Path(experiment)/'experiment.json',{})
    name = metadata.get('checkpoint_files',{}).get(kind,default)
    if Path(name).name!=name or not name.endswith('.pt'):
        raise ValueError('实验文件清单非法')
    return Path(experiment)/name
