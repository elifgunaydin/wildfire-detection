# Uydu Görüntülerinden Orman Yangını Tespiti

Uydu görüntülerini **yangın / yangın yok** olarak sınıflandıran bir derin öğrenme projesi. Sıfırdan tasarlanan bir CNN, üç transfer öğrenme modeliyle (ResNet50, MobileNetV2, DenseNet121) karşılaştırılır ve kararlar Grad-CAM ile görselleştirilir.

## Yöntem

- **Ön işleme:** 224x224 boyutlandırma ve LAB renk uzayında CLAHE ile kontrast iyileştirme
- **Custom CNN:** 3 Conv2D bloğu (32, 64, 128 filtre), BatchNorm, MaxPooling, Dense(256), Dropout(0.5); rastgele çevirme ve döndürme ile veri artırma
- **Transfer öğrenme:** ImageNet ağırlıklı, dondurulmuş taban ve yeni sınıflandırma katmanı
- **Eğitim:** Adam, binary cross-entropy, en fazla 15 epoch, EarlyStopping

![CLAHE öncesi ve sonrası](images/clahe.jpg)

## Sonuçlar

Notebook'taki sınıflandırma raporundan alınmıştır. Precision, recall ve F1 değerleri "Wildfire" sınıfına aittir.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Custom CNN | %96,3 | 0,988 | 0,944 | 0,966 |
| ResNet50 | %90,7 | 0,917 | 0,914 | 0,915 |
| MobileNetV2 | %96,5 | 0,973 | 0,963 | 0,968 |
| DenseNet121 | %96,6 | 0,972 | 0,966 | 0,969 |

![Karmaşıklık matrisleri](images/confusion_matrix.png)

![Grad-CAM](images/gradcam.jpg)

### Sınırlılık

Doğrulama ve test verisi, `valid` klasörünün karıştırılıp ikiye bölünmesiyle elde edilir; veri setinin ayrı `test` klasörü kullanılmaz. Karıştırma her geçişte yenilendiği için iki yarı arasında örtüşme olabilir ve skorlar çalıştırmalar arasında biraz değişir.

## Çalıştırma

1. [Wildfire Prediction Dataset](https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset) veri setini Kaggle'da bir notebook'a ekleyin.
2. `wildfire_detection.ipynb` dosyasını yükleyip GPU ile çalıştırın.

Yerelde çalıştırmak için veri setini indirin, ilk hücredeki `base_dir` yolunu değiştirin ve bağımlılıkları kurun:

```bash
pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn
```

## Dosyalar

- `wildfire_detection.ipynb`: kod ve çıktılar
- `rapor.pdf`: ayrıntılı proje raporu
