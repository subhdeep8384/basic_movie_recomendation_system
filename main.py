import os 
import pickle
from typing import Optional , List , Dict , Any , Tuple
import numpy as np 
import pandas as pd
import httpx
from fastapi import FastAPI , HTTPException , Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv


load_dotenv()
TMDB_API_KEY = os.getenv('TMDB_API_KEY')
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w500"

if not TMDB_API_KEY:
    # if the api key is not present then throw an error at the runtime
    raise RuntimeError("TMDB_API_KEY is not set")

app = FastAPI(title="Movie recomendation system" , description="lawda")

app.add_middleware(
    CORSMiddleware ,
    allow_origins=["*"] ,
    allow_credentials=True ,
    allow_methods=["*"] ,
    allow_headers=["*"]
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# D:\movie recomendation system\models\dk.pkl
DF_PATH = os.path.join(BASE_DIR, "./model/dk.pkl")
# D:\movie recomendation system\models\indices.pkl
INDICIES_PATH = os.path.join(BASE_DIR, "./model/indices.pkl")
# D:\movie recomendation system\models\tfidf_matrix.pkl
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "./model/tfidf_matrix.pkl")
# D:\movie recomendation system\models\tfidf.pkl
TFIDF_PATH = os.path.join(BASE_DIR, "./model/tfidf.pkl")



df : Optional[pd.DataFrame] = None 
indices_obj : Any = None 
tfidf_matrix :Any = None
tfidf_obj : Any = None
TITLE_TI_IDX : Optional[Dict[str , int]] = None

class TMDBMovieCard(BaseModel):
    tmdb_id :int 
    title : str 
    poster_url :Optional[str] = None 
    release_date : Optional[str] = None 
    vote_average :Optional[float] = None 

class TMDBMovieDetails(BaseModel):
    tmdb_id : int 
    title : str 
    overview : Optional[str] = None 
    release_date :Optional[str] = None 
    poster_url : Optional[str] = None 
    backdrop_url : Optional[str] =None 
    genres : List[str] = [] 

class TFIDFRecItem(BaseModel):
    title : str 
    score : float
    tmdb : Optional[TMDBMovieCard] = None

class SearchBundleResponse(BaseModel):
    query: str 
    movie_details : TMDBMovieDetails
    tfidf_recommendations : List[TFIDFRecItem]
    genre_recommendations : List[TFIDFRecItem]


    
