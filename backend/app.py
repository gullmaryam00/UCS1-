from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import pandas as pd
import numpy as np

from catboost import CatBoostRegressor

# ======================
# Load Model
# ======================

model=CatBoostRegressor()

model.load_model("optimized_catboost_UCS.cbm")


# ======================
# FastAPI
# ======================

app=FastAPI()

app.add_middleware(

CORSMiddleware,

allow_origins=["*"],

allow_credentials=True,

allow_methods=["*"],

allow_headers=["*"],

)


# ======================
# Schema
# ======================

class UCSInput(BaseModel):

 Clay:float
 Silt:float
 LL:float
 PL:float
 PI:float
 DryDensity:float
 SiO2:float
 Al2O3:float
 CaOlime:float
 Mixing:float
 CuringDays:float
 WaterContent:float


# ======================
# Root
# ======================

@app.get("/")

def root():

 return{"message":"Backend Running OK"}


# ======================
# Predict
# ======================

@app.post("/predict")

def predict(data:UCSInput):

 df=pd.DataFrame([data.dict()])


 # auto PI

 df["PI"]=df["LL"]-df["PL"]


 # Catboost categorical

 df["Mixing"]=df["Mixing"].astype(int).astype(str)


 # IMPORTANT

 if "Dry Density" in model.feature_names_:

  df.rename(columns={"DryDensity":"Dry Density"},inplace=True)


 # match training columns

 df=df[model.feature_names_]


 ucs=model.predict(df)[0]


 return{"ucs":round(float(ucs),3)}