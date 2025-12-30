from huggingface_hub import snapshot_download
import os

def model_indir():
    # Kullanıcıdan model adını al (Örn: facebook/opt-125m)
    repo_id = input("İndirmek istediğiniz modelin tam adını girin (kullanıcı/model): ").strip()
    
    # Kaydedilecek dizini belirle
    kayit_dizini = repo_id.replace("/", "_")
    
    print(f"\n'{repo_id}' modeli '{kayit_dizini}' klasörüne indiriliyor...")
    
    try:
        # Modeli indir
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=kayit_dizini,
            local_dir_use_symlinks=False  # Dosyaları doğrudan klasöre kopyalar
        )
        print(f"\nBaşarılı! Model şuraya indirildi: {os.path.abspath(path)}")
        
    except Exception as e:
        print(f"\nBir hata oluştu: {e}")
        print("Model adını doğru girdiğinizden veya internet bağlantınızdan emin olun.")

if __name__ == "__main__":
    model_indir()