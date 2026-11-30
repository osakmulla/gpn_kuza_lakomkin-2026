import numpy as np
import pandas as pd
from sklearn_emeans import EMeans

def smooth_labels(labels, times, width):
    times = np.array(times)
    smoothed = labels.copy()
    for i in range(len(labels)):
        mask = (times >= times[i] - width) & (times <= times[i] + width)
        window_labels = labels[mask]
        if len(window_labels) > 0:
            vals, counts = np.unique(window_labels, return_counts=True)
            smoothed[i] = vals[np.argmax(counts)]
    return smoothed

def main():
    df = pd.read_csv('data/processed/clean.csv')
    
    pump = (df['ManifoldPressure'] > 1.0).astype(int)
    rotor = (df['Turn_rotor'] > 5.0).astype(int)
    bottom = (df['BitPosition'] < 3.0).astype(int)
    wedge = (df['WedgePosition'] > 0.5).astype(int)
    
    df['block_diff'] = df.groupby('series_id')['TravelingBlockPosition'].diff().fillna(0)
    moving = (df['block_diff'].abs() > 0.1).astype(int)

    X_states = np.column_stack((pump, rotor, bottom, wedge, moving))

    print("Обучаем e-means на 9 кластерах")
    emeans = EMeans(n_clusters=9, n_epochs=10, random_state=42)
    emeans.fit(X_states)
    
    centers = emeans.cluster_centers_
    
    rule_centers = np.round(centers).astype(int)
    
    print("Найденные e-means правила (насос, ротор, забой, клинья, движение):")
    print(rule_centers)

    labels = emeans.predict(X_states)

    df['label'] = labels
    smoothed_labels = np.zeros(len(df), dtype=int)
    
    for sid in df['series_id'].unique():
        mask = df['series_id'] == sid
        times = pd.to_datetime(df.loc[mask, 'Time']).astype('int64') // 10**9
        times = times - times.min()
        smoothed_labels[mask] = smooth_labels(labels[mask], times, 30)

    pd.DataFrame({'ID': df['ID'], 'operation': smoothed_labels}).to_csv('submission/emeans_rules_smooth.csv', index=False)
    print("Сохранено в submission/emeans_rules_smooth.csv")

if __name__ == '__main__':
    main()