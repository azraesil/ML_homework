# Müşteri Ayrılma Tahmini Ara Ödevi

Bu repo, Türkiye Yapay Zeka Akademisi ve Huawei Bootcamp sürecindeki makine öğrenmesi ara ödevim için hazırlandı. 

## Projede Ne Yaptım?
Buradaki temel amacım, bir müşterinin yaş, gelir, abonelik süresi, destek talebi sayısı ve yaşadığı şehir gibi bilgilerine bakarak şirketten ayrılıp ayrılmayacağını (Churn) tahmin edebilmek. Hedef değişkenimiz olan Churn için 0 müşterinin kalacağını, 1 ise ayrılacağını temsil ediyor. Bu problemi çözerken baştan sona temel bir makine öğrenmesi akışı (veri ön işleme, modelleme, test) kurmaya çalıştım.

## Kullandığım Araçlar ve Modeller
* Dil: Python
* Kütüphaneler: pandas, numpy, scikit-learn
* Denediğim Modeller:Logistic Regression, K-Nearest Neighbors (KNN) ve ödeve ek olarak Decision Tree.

## Kodları Nasıl Çalıştırabilirsiniz?
Projeyi kendi ortamınızda test etmek isterseniz terminal üzerinden şu adımları izleyebilirsiniz:

1. Öncelikle gerekli kütüphaneleri kuralım:
   `pip install -r requirements.txt`

2. Daha sonra kod akışını ve çıktıları görmek için ana dosyayı çalıştırabilirsiniz:
   `python churn_prediction.py`