import ast
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from inkling_bench.vllm_fp8_adapter import install


class Tensor:
    def __init__(self,shape,dtype='fp8',strides=(32768,256,4096,1)):
        self.shape,self.dtype,self.strides=shape,dtype,strides
    def stride(self,index=None):
        return self.strides if index is None else self.strides[index]


class NativeServingDispatch(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        root=Path(self.temp.name)/'vllm'
        ops=root/'models/inkling2/nvidia/ops';ops.mkdir(parents=True)
        (ops.parent/'attention.py').write_text('        supported: tuple[str, ...] = ("auto", "bfloat16")\n')
        kernel=ops/'attention_sm90.py'
        kernel.write_text('def rel_attention(*args, **kwargs): pass\n')
        fake=types.ModuleType('vllm');fake.__file__=str(root/'__init__.py')
        with patch.dict('sys.modules',{'vllm':fake}),patch('inkling_bench.native_attention_source.build_source',return_value='def rel_attention(*args, **kwargs): pass\n'):
            self.metadata=install(native_attention=True)
        tree=ast.parse(kernel.read_text())
        dispatch=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rel_attention'][-1]
        namespace=dict(torch=types.SimpleNamespace(float8_e4m3fn='fp8'),MODE_OUT_LSE=0,
                       _native_fp8_rel_attention=lambda *a,**kw:('native',a,kw),
                       _bf16_math_rel_attention=lambda *a,**kw:('baseline',a,kw))
        exec(compile(ast.Module(body=[dispatch],type_ignores=[]),'<dispatch>','exec'),namespace)
        self.dispatch=namespace['rel_attention']
        self.q=Tensor((256,24,128),'bf16')
        self.k=Tensor((20,128,8,128));self.v=Tensor((20,128,8,128))
        self.kw=dict(mode=0,num_splits=1,max_query_len=128,window=1024)

    def tearDown(self):self.temp.cleanup()

    def test_native_prefill_preserves_arguments(self):
        marker=object()
        selected,args,kwargs=self.dispatch(self.q,self.k,self.v,None,None,marker,**self.kw)
        self.assertEqual(selected,'native')
        self.assertIs(args[5],marker)
        self.assertEqual(kwargs,self.kw)
        self.assertEqual(len(self.metadata),3)

    def test_decode_split_and_small_queries_fall_back(self):
        for change in [dict(mode=1),dict(mode=2),dict(num_splits=2),dict(max_query_len=127)]:
            with self.subTest(change=change):
                self.assertEqual(self.dispatch(self.q,self.k,self.v,None,None,object(),**dict(self.kw,**change))[0],'baseline')

    def test_unsupported_layout_dtype_and_bias_fall_back(self):
        cases=[(Tensor((256,16,128)),self.k,self.v,object()),
               (Tensor((256,24,64)),self.k,self.v,object()),
               (self.q,Tensor(self.k.shape,'bf16'),self.v,object()),
               (self.q,self.k,Tensor(self.v.shape,strides=(32768,1,4096,128)),object()),
               (self.q,self.k,self.v,None)]
        for q,k,v,bias in cases:
            self.assertEqual(self.dispatch(q,k,v,None,None,bias,**self.kw)[0],'baseline')


if __name__=='__main__':unittest.main()
