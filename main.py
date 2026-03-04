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
print("Base path is ::::::::::::::::::::::::::::" , BASE_DIR)
# D:\movie recomendation system\models\dk.pkl
DF_PATH = os.path.join(BASE_DIR,"models" , "dk.pkl")
# D:\movie recomendation system\models\indices.pkl
INDICIES_PATH = os.path.join(BASE_DIR, "models", "indices.pkl")
# D:\movie recomendation system\models\tfidf_matrix.pkl
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "models" ,"tfidf_matrix.pkl")
# D:\movie recomendation system\models\tfidf.pkl
TFIDF_PATH = os.path.join(BASE_DIR, "models" , "tfidf.pkl")



df : Optional[pd.DataFrame] = None 
indices_obj : Any = None 
tfidf_matrix :Any = None
tfidf_obj : Any = None
TITLE_TO_IDX : Optional[Dict[str , int]] = None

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


def norm_title(title : str ) -> str :
    return str(title).strip().lower()

def make_img_url(path : Optional[str]) -> Optional[str]:
    if not path :
        return None 
    return f"{TMDB_IMG_BASE}{path}"

async def tmdb_get(path : str , params : Dict[str , Any]) ->Dict[str , Any]:
    q = dict(params)
    q["api_key"] = TMDB_API_KEY
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(f"{TMDB_BASE}/{path}" , params=q)
    except httpx.RequestError as e :
        raise HTTPException(
            status_code=502,
            detail="Network error"
        )
    if r.status_code != 200 :
        raise HTTPException(
            status_code=502 , 
            detail=f"TMDB error {r.status_code} : {r.text}"
        )
    return r.json()

async def tmdb_cards_from_results(results : List[dict] , limit : int = 20) -> List[TMDBMovieCard]:
    out : List[TMDBMovieCard] = []
    for m in (results or [] )[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title= m.get("title")  or m.get("name") or "",
                poster_url=make_img_url(m.get("poster_path")),
                release_date=m.get("release_date") or "",
                vote_average=m.get("vote_average") or 0.0
            )
        ) 
    return out 


async def tmdb_movie_details(movie_id : int ) -> TMDBMovieDetails:
    data = await tmdb_get(f"movie/{movie_id}" , {"language" : "en-us"}) 
    return TMDBMovieDetails(
        tmdb_id=int(data["id"]),
        title=data.get("title") or "" ,
        overview=data.get("overview") or "",
        release_date=data.get("release_date") or "" ,
        poster_url=make_img_url(data.get("poster_path")),
        backdrop_url=make_img_url(data.get("backdrop_path")),
        genres=data.get("genres" , []) or []
    )

async def tmdb_search_movies(query : str , page : int = 1) -> Dict[str , Any] :
    return await tmdb_get(f"/search/movie" , {
        "query" : query ,
        "page" : page ,
        "include_adult" : True ,
        "language" : "en-us"
    })

async def tmdb_search_first(query : str )->Optional[Dict]:
    data = await tmdb_search_movies(query , page = 1)
    result = data.get("results" , [])
    return result[0] if result else None 



def build_title_idx_map(indices : Any )-> Dict[str , int ]:
    title_to_idx : Dict[str , int] = {}

    if isinstance(indices , dict):
        for k , v in indices.items() :
            title_to_idx[norm_title(k)] = int(v)
        return title_to_idx
    try:
        for k , v in indices.items() :
            title_to_idx[norm_title(k)] = int(v)
            return title_to_idx
    except Exception as e :
        raise RuntimeError(
            "indices.pkl must be dict or pandas series like object"
        )
    
def get_local_idx_by_title(title : str ) -> int :
    global TITLE_TO_IDX
    if TITLE_TO_IDX is None :
        raise HTTPException(status_code=500 , detail="Index not loaded")
    key = norm_title(title=title)
    if key in TITLE_TO_IDX:
        return int(TITLE_TO_IDX[key])
    raise HTTPException(
        status_code=404 , 
        detail=f"Title {title} not found"
    )

def tfidf_recommned_titles(query_title : str , top_n : int = 10 )-> List[Tuple[str , float]]:

    global df , tfidf_matrix
    if df is None or tfidf_matrix is None :
        raise HTTPException(
            status_code=500 , detail="Model not loaded")

    idx = get_local_idx_by_title(query_title)
    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().rave;()

    order = np.argsort(-scores)

    out : List[Tuple[str , float]] = [] 
    for i in order :
        if int(i) == int(idx) :
            continue
        try:
            title_i = str(df.iloc[int(i)]["title"])  
        except Exception as e :
            continue
        out.append((title_i , float(scores[i])))
        if len(out) >= top_n:
            break
    return out 

async def attact_tmdb_card_by_title(title : str ) -> Optional[TMDBMovieCard]:
    try:
        m = await tmdb_search_first(title)
        if not m :
            return None 
        return TMDBMovieCard(
            tmdb_id=int(m["id"]),
            title=m.get("title") or m.get("name") or "",
            poster_url=make_img_url(m.get("poster_path")),
            release_date=m.get("release_date") or "",
            vote_average=m.get("vote_average") or 0.0
        )
    except Exception as e :
        return None 
    

@app.on_event("startup")
def load_pickles():
    global df , indices_obj , tfidf_matrix , tfidf_obj , TITLE_TO_IDX
    with open(DF_PATH, "rb") as f :
        df = pickle.load(f)
    with open(INDICIES_PATH, "rb") as f :
        indices_obj = pickle.load(f)
    with open(TFIDF_MATRIX_PATH, "rb") as f :
        tfidf_matrix = pickle.load(f) 
    with open(TFIDF_PATH, "rb") as f :
        tfidf_obj = pickle.load(f)
    TITLE_TO_IDX = build_title_idx_map(indices_obj)

    if df is None or "title" not in df.columns:
        raise RuntimeError("df must have a column named title")
    

@app.get("/health")
def health():
    return {"status" : "ok"}

@app.get("/home" , response_model=List[TMDBMovieCard])
async def home(
    category : str = Query("popular"),
    limit : int = Query(20 , ge=1 , le=50),
):
    try:
        if category == "trending":
            data = await tmdb_get("trending/movie/day" ,{"language" :"en-us"})
            return await tmdb_cards_from_results(data.get("results" , []) , limit=limit)
        if category not in {"popular" , "top_rated" , "upcoming" , "now_playing"} :
            raise HTTPException(
                status_code=400 ,
                detail=f"Category {category} not supported"
            )
        data = await tmdb_get(f"movie/{category}" , {"language" : "en-us" , "page" : 1})
        return await tmdb_cards_from_results(data.get("results" ,[] , limit=limit))
    
    except Exception as e :
        raise HTTPException(
            status_code=500 ,
            detail=f"Error while fetching data from TMDB {e}"
        )
        
@app.get("/tmdb/search")
async def tmdb_search(query: str = Query(... , min_length=1) ,page : int = Query(1 , ge=1 , le=10)):
    return await tmdb_search_movies(query , page )

@app.get("/tmdb/card/{tmdb_id}" , response_model=TMDBMovieDetails)
async def movie_detials_route(tmdb_id : int ):
    return await tmdb_movie_details(tmdb_id)


@app.get("/recommend/genre" , response_model=List[TMDBMovieCard])
async def recommend_genre(tmdb_id : int = Query(...) ,limit : int = Query(18 , ge=1 , le=50)):
    details = await tmdb_movie_details(tmdb_id)
    if not details.genres:
        return [] 
    genre_id = details.genres[0]["id"]
    discover = await tmdb_get("discover/movie" ,{
        "with_genres" : genre_id ,
        "language" : "en-us" ,
        "sort_by" : "popularity.desc" ,
        "page" : 1
    })
    card = await tmdb_cards_from_results(discover.get("results" , [] , limit= limit ))
    return [c for c in card if c.tmdb_id != tmdb_id]

@app.get("/recommend/tfidf")
async def recommend_tfidf(title : str = Query(... , min_length=1) ,top_n : int = Query(10 , ge=1 , le=50)):
    recs = tfidf_recommned_titles(title , top_n=top_n)
    return [{"title" : t , "score": s} for t , s in recs]

@app.get("/movie/search" , response_model=SearchBundleResponse)
async def search_bundle(query : str = Query(... , min_length=1) ,
                        tfidf_top_n : int = Query(12 , ge=1 , le=30),
                        genre_limit : int = Query(12 , ge=1 , le=30)):
    best = await tmdb_search_first(query)
    if not best :
        raise HTTPException(
            status_code=404 , 
            detail=f"No movie found for {query}"
        )
    
    tmdb_id = int(best["id"])
    details = await tmdb_movie_details(tmdb_id)

    tfidf_items : List[TFIDFRecItem] = []
    recs : List[Tuple[str , float]] =  []

    try :
        recs = tfidf_recommned_titles(details.title , top_n=tfidf_top_n)
    except Exception as e :
        try:
            recs = tfidf_recommned_titles(query , top_n=tfidf_top_n)
        except Exception as e :
            recs = []
    
    for title , score in recs:
        card = await attact_tmdb_card_by_title(title)
        tfidf_items.append(TFIDFRecItem(title=title , score=score , tmdb=card ))
    genre_recs : List[TMDBMovieCard] =[] 
    if details.genres:
        genre_recs = details.genres[0]["id"]
        discover = await tmdb_get("discover/movie" , {
            "with_genres" : genre_recs ,
            "language" : "en-us" ,
            "sort_by" : "popularity.desc" ,
            "page" : 1
        },)
        cards = await tmdb_cards_from_results(
            discover.get("results" , [] ) , limit=genre_limit
        )

        genre_recs =[c for c in cards if c.tmdb_id != details.tmdb_id]
        return SearchBundleResponse(
            query=query,
            movie_details=details,
            tfidf_recommendations=tfidf_items,
            genre_recommendations=genre_recs
        )