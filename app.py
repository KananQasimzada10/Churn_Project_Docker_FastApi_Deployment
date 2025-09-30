import gradio as gr
import joblib
import pandas as pd
import numpy as np
import os

# Heroku-da deployment üçün: Bəzən modellər birbaşa kök qovluğundan yüklənməlidir.
MODEL_PATH = 'best_xgb_model.pkl'
PREPROCESSOR_PATH = 'data_preprocessor.pkl'

# Modeli və Preprocessor'u yüklə
try:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
except FileNotFoundError:
    raise Exception("Model və ya Preprocessor faylları tapılmadı!")

# Gradio üçün əsas proqnozlaşdırma funksiyası
def predict_churn(*args):
    """Gradio interfeysindən alınan giriş verilənləri ilə proqnozlaşdırma edir."""
    
    # Notebook faylındakı 20 xüsusiyyəti Pandas DataFrame-ə çevirmək üçün
    feature_names = [
        'cinsiyyət', 'müddəti', 'tərəfdaş', 'asılı olanlar', 'TelefonXidməti', 
        'çoxsaylı xəttlər', 'İnternet servisi', 'onlayn təhlükəsizlik', 
        'onlayn yedəkləmə', 'Cihazın Mühafizəsi', 'texniki dəstək', 
        'canli tv', 'filmlər', 'müqavilə', 'Kağızsız Hesablaşma', 
        'ödəniş metodu', 'Aylıq Ödənişlər', 'Ümumi ödənişlər', 
        'TelefonXidməti_FE', 'KağızsızHesablaşma_FE', 'Count_Payment'
    ]
    
    # args-ı DataFrame-ə yığ
    input_data = pd.DataFrame([args], columns=feature_names)
    
    # NOTE: Notebook'da olan "Ümumi ödənişlər" sütununun tipi ilə bağlı problemləriniz 
    # ola bilər. Əmin olun ki, bu sütun rəqəm tipindədir.
    input_data['Ümumi ödənişlər'] = pd.to_numeric(input_data['Ümumi ödənişlər'], errors='coerce')

    # Preprocessing
    processed_data = preprocessor.transform(input_data)
    
    # Proqnoz
    prediction_proba = model.predict_proba(processed_data)[:, 1][0]
    
    # Nəticə
    risk_percent = f"{prediction_proba * 100:.2f}%"
    
    if prediction_proba >= 0.5:
        status = "YÜKSƏK RİSK (Müştəri Axını Gözlənilir)"
    else:
        status = "AŞAĞI RİSK (Müştəri Qalacaq)"
        
    return status, risk_percent

# 3. Gradio Interfeysinin Təyini (UI)
# Gradio-nun hər bir komponenti predict_churn funksiyasının bir arqumentinə uyğundur.

iface = gr.Interface(
    fn=predict_churn,
    title="Müştəri Axını Proqnozlaşdırıcısı 🇦🇿 (Gradio)",
    description="Giriş parametrlərini daxil edin və müştərinin şirkətdən ayrılma riskini proqnozlaşdırın.",
    inputs=[
        # Cinsiyyət
        gr.Dropdown(choices=["Kişi", "Qadın"], label="Cinsiyyət", value="Kişi"),
        # Müddəti (int)
        gr.Slider(minimum=0, maximum=72, step=1, label="Müddəti (ay)", value=12),
        # Tərəfdaş, Asılı olanlar
        gr.Dropdown(choices=["Bəli", "Yox"], label="Tərəfdaş", value="Bəli"),
        gr.Dropdown(choices=["Bəli", "Yox"], label="Asılı Olanlar", value="Yox"),
        # Xidmətlər
        gr.Dropdown(choices=["Bəli", "Yox"], label="Telefon Xidməti", value="Bəli"),
        gr.Dropdown(choices=["Yox", "Bəli", "İnternet servisi yoxdur"], label="Çoxsaylı Xəttlər", value="Yox"),
        gr.Dropdown(choices=["DSL", "Fiber optik", "Yox"], label="İnternet Servisi", value="Fiber optik"),
        gr.Dropdown(choices=["Yox", "Bəli", "İnternet servisi yoxdur"], label="Onlayn Təhlükəsizlik", value="Bəli"),
        gr.Dropdown(choices=["Yox", "Bəli", "İnternet servisi yoxdur"], label="Onlayn Yedəkləmə", value="Bəli"),
        gr.Dropdown(choices=["Yox", "Bəli", "İnternet servisi yoxdur"], label="Cihazın Mühafizəsi", value="Yox"),
        gr.Dropdown(choices=["Yox", "Bəli", "İnternet servisi yoxdur"], label="Texniki Dəstək", value="Yox"),
        gr.Dropdown(choices=["Yox", "Bəli", "İnternet servisi yoxdur"], label="Canlı TV", value="Bəli"),
        gr.Dropdown(choices=["Yox", "Bəli", "İnternet servisi yoxdur"], label="Filmlər", value="Bəli"),
        # Müqavilə və Ödəniş
        gr.Dropdown(choices=["ayliq", "1 illik", "2 illik"], label="Müqavilə", value="ayliq"),
        gr.Dropdown(choices=["Bəli", "Yox"], label="Kağızsız Hesablaşma", value="Bəli"),
        gr.Dropdown(choices=["Elektron çek", "Poçtla yoxlama", "bank köçürməsi (avtomatik)", "kredit karti (avtomatik)"], label="Ödəniş Metodu", value="Elektron çek"),
        # Rəqəmsal Dəyərlər
        gr.Slider(minimum=18.0, maximum=120.0, step=0.01, label="Aylıq Ödənişlər", value=70.0),
        gr.Number(label="Ümumi Ödənişlər", value=800.0), # Input'un tipi
        # Feature Engineering Sütunları (Modeliniz tələb edirsə!)
        gr.Dropdown(choices=["Bəli", "Yox"], label="Telefon Xidməti (FE)", value="Bəli"),
        gr.Dropdown(choices=["Bəli", "Yox"], label="Kağızsız Hesablaşma (FE)", value="Bəli"),
        gr.Number(label="Ödəniş Sayı (Count_Payment)", value=1.0)
    ],
    outputs=[
        gr.Textbox(label="Proqnoz Nəticəsi"),
        gr.Textbox(label="Axın Ehtimalı")
    ],
    allow_flagging='never'
)

# 4. Tətbiqi Başlatma
if __name__ == "__main__":
    # Gradio-nun Heroku-da işləməsi üçün 0.0.0.0 hostunu istifadə edin
    iface.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))