import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from check_environment import check_environment


def test_ssl_error_is_reported_before_training_imports():
    requested=[]
    def fake_import(name):
        requested.append(name)
        raise ImportError('libssl.so.3 missing')
    with pytest.raises(ImportError,match='libssl'):check_environment(fake_import)
    assert requested==['ssl']


def test_https_missing_does_not_import_training_libraries():
    requested=[]
    def fake_import(name):
        requested.append(name)
        return SimpleNamespace(OPENSSL_VERSION='test',__file__='broken-http.py')
    with pytest.raises(RuntimeError,match='HTTPSConnection is missing'):check_environment(fake_import)
    assert requested==['ssl','http.client']


def test_nltk_import_failure_is_caught_before_torch():
    requested=[]
    def fake_import(name):
        requested.append(name)
        if name=='ssl':return SimpleNamespace(OPENSSL_VERSION='test')
        if name=='http.client':return SimpleNamespace(HTTPSConnection=object)
        raise AttributeError('NLTK cannot import HTTPSConnection')
    with pytest.raises(AttributeError,match='NLTK'):check_environment(fake_import)
    assert 'torch' not in requested


def test_real_environment_imports_without_initializing_cuda():
    root=Path(__file__).resolve().parents[1]
    code="import torch; from check_environment import check_environment; check_environment(); assert not torch.cuda.is_initialized()"
    result=subprocess.run([sys.executable,'-c',code],cwd=root,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert 'Evaluation imports and ROUGE-L OK' in result.stdout
