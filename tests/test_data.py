import pandas as pd
from src.data_generation import generate_data
from src.preprocessing import validate_data

def test_generator_shape_and_targets():
    df=generate_data(250,123)
    assert len(df)==250
    assert df.remaining_tread_mm.between(1,10).all()
    assert df.premature_wear.isin([0,1]).all()

def test_validation():
    assert validate_data(generate_data(100))
