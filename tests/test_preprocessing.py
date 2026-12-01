import pandas as pd
from src.preprocessing import build_preprocessor

def test_preprocessor_handles_missing():
    df=pd.DataFrame({"x":[1.,None,3.],"cat":["a","b",None]})
    prep=build_preprocessor(df)
    out=prep.fit_transform(df)
    assert out.shape[0]==3
