from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# 1. Modeli və Preprocessor'u Yüklə (Sizdəki fayl adları ilə əvəz edin)
model = joblib.load('best_xgb_model.pkl')
preprocessor = joblib.load('data_preprocessor.pkl')

# 2. FastAPI tətbiqini yarat
app = FastAPI(
    title="Churn Prediction API",
    description="Müştəri Axını Proqnozlaşdırma Modeli"
)

# 3. Giriş Məlumatı üçün Pydantic Modeli yarat
# Məlumat dəstinizdəki sütun adları ilə uyğunlaşdırın

# Müştəri Axını modelinə ötürüləcək giriş verilənləri (Input Data) üçün Pydantic Modeli
class CustomerFeatures(BaseModel):
    # Əsas müştəri və müddət xüsusiyyətləri
    cinsiyyət: str
    müddəti: int
    tərəfdaş: str
    asılı_olanlar: str
    
    # Xidmət xüsusiyyətləri
    TelefonXidməti: str  # Əsas Telefon Xidməti
    çoxsaylı_xəttlər: str
    İnternet_servisi: str
    onlayn_təhlükəsizlik: str
    onlayn_yedəkləmə: str
    Cihazın_Mühafizəsi: str
    texniki_dəstək: str
    canli_tv: str
    filmlər: str
    
    # Ödəniş və Müqavilə xüsusiyyətləri
    müqavilə: str
    Kağızsız_Hesablaşma: str  # Əsas Kağızsız Hesablaşma
    ödəniş_metodu: str
    
    # Rəqəmsal ödəniş xüsusiyyətləri
    Aylıq_Ödənişlər: float
    Ümumi_ödənişlər: float
    
    # Notebook'unuzda yaradılan Feature Engineering xüsusiyyətləri (TelefonXidməti & KağızsızHesablaşma)
    # Qeyd: Bu xüsusiyyətlərin adlarını Python dəyişəni qaydalarına uyğun olaraq alt-xətt (underscore) ilə yazmışam.
    # Əgər modeldə istifadə etdiyiniz adlar fərqli idisə, lütfən dəyişdirin.
    TelefonXidməti_FE: str  # TelefonXidməti sütunundan ayrılmış xüsusiyyət
    KağızsızHesablaşma_FE: str  # KağızsızHesablaşma sütunundan ayrılmış xüsusiyyət
    
    # Sayılan Ödəniş xüsusiyyəti (Notebook'un sonunda görünür)
    Count_Payment: float
    
    # FastAPI'nin Pydantic modelinin giriş nümunəsini (Example) düzgün göstərməsi üçün
    class Config:
        json_schema_extra = {
            "example": {
                "cinsiyyət": "Kişi",
                "müddəti": 23,
                "tərəfdaş": "Bəli",
                "asılı_olanlar": "Yox",
                "TelefonXidməti": "Bəli",
                "çoxsaylı_xəttlər": "Yox",
                "İnternet_servisi": "DSL",
                "onlayn_təhlükəsizlik": "Bəli",
                "onlayn_yedəkləmə": "Yox",
                "Cihazın_Mühafizəsi": "Yox",
                "texniki_dəstək": "Yox",
                "canli_tv": "Yox",
                "filmlər": "Yox",
                "müqavilə": "ayliq",
                "Kağızsız_Hesablaşma": "Bəli",
                "ödəniş_metodu": "Elektron çek",
                "Aylıq_Ödənişlər": 50.05,
                "Ümumi_ödənişlər": 1151.15,
                "TelefonXidməti_FE": "Bəli",
                "KağızsızHesablaşma_FE": "Bəli",
                "Count_Payment": 1.0
            }
        }

# 4. Proqnozlaşdırma Endpoint'i yarat
@app.post("/predict")
def predict_churn(features: CustomerFeatures):
    # Giriş datalarını DataFrame-ə çevir
    input_df = pd.DataFrame([features.dict()])
    
    # 1. Preprocessing (Notebook'da etdiyiniz kimi, bu hissəni təkrar yazmalısınız)
    # Modelinizi hazırladığınız şəkildə preprocessor obyektinizi istifadə edin
    processed_data = preprocessor.transform(input_df) # Əgər preprocessor Pipeline obyektidirsə
    
    # 2. Proqnozlaşdırma et
    # Churn proqnozlaşdırma modelinizin istəyinə uyğun
    prediction_proba = model.predict_proba(processed_data)[:, 1]
    churn_status = "Bəli" if prediction_proba[0] > 0.5 else "Yox"

    return {
        "musteri_axini_ehtimali": f"{prediction_proba[0]:.4f}",
        "proqnoz": churn_status
    }

# 5. Sağlamlıq Yoxlanışı (Optional)
@app.get("/")
def home():
    return {"status": "ok", "message": "Churn Prediction API işləyir!"}