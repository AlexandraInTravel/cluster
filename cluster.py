import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans #алгоритм для деления на кластеры
from sklearn.preprocessing import RobustScaler #инструмент для приведения чисел к единому масштабу

#функция для загрузки и подготовки данных
def prepare_data(filename):
    df = pd.read_csv(filename)
    numeric_df = df.select_dtypes(include=['number']) #берем только числовые колонки
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(numeric_df)
    return df, scaler, X_scaled

#функция для поиска лучшего количества кластеров
def find_best_k(X_scaled):
    best_k = 2 #начнем с двух
    prev_inertia = 0 #будет хранить предыдущий разброс
    
    for k in range(2, 7): #проверяем от 2 до 6
        km = KMeans(n_clusters=k, random_state=10, n_init=10)
        km.fit(X_scaled)
        inertia = km.inertia_
        
        if k == 2:
            #для первых двух кластеров просто запоминаем разброс
            prev_inertia = inertia
            best_k = k
        else:
            #если разброс уменьшился хотя бы на 15%, значит это число лучше
            if inertia < prev_inertia * 0.85:
                prev_inertia = inertia
                best_k = k
            else:
                #если разброс почти не изменился, дальше проверять нет смысла
                break
                
    return best_k

#делим на кластеры
def run_kmeans(df, X_scaled, scaler, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=10, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    return centers

#рисуем график
def show_chart(df, centers):
    plt.figure(figsize=(8, 6))
    plt.scatter(df['feature_1'], df['feature_2'], c=df['cluster'], cmap='coolwarm', alpha=0.7)
    plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='*', s=250)
    plt.xlabel('feature 1')
    plt.ylabel('feature 2')
    plt.show()

#запуск
df, scaler, X_scaled = prepare_data('dataset.csv')
k = find_best_k(X_scaled) #программа сама ищет число кластеров
print(f"выбрано кластеров: {k}")
centers = run_kmeans(df, X_scaled, scaler, k)
print(df['cluster'].value_counts())
show_chart(df, centers)