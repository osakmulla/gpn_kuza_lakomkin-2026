import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score

def load_and_clean(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    
    if len(df.columns) >= 2:
        rename_dict = {df.columns[1]: 'operation'}
        df = df.rename(columns=rename_dict)
        
    df = df[['ID', 'operation']].sort_values('ID').reset_index(drop=True)
    return df

def count_transitions(labels):
    return (np.diff(labels) != 0).sum()

def compare_files(file1, file2, name1, name2):
    print(f"\n{'='*50}")
    print(f"Сравниваем: {name1} и {name2}")
    print(f"{'='*50}")
    
    df1 = load_and_clean(file1)
    df2 = load_and_clean(file2)
    
    if not (df1['ID'] == df2['ID']).all():
        print("ОШИБКА: ID не совпадают!")
        return

    labels1 = df1['operation'].values
    labels2 = df2['operation'].values
    
    ari = adjusted_rand_score(labels1, labels2)
    print(f"ARI (похожесть алгоритмов): {ari:.4f}")
    
    f1 = f1_score(labels1, labels2, average='macro')
    print(f"Macro F1 (сходство классов): {f1:.4f}")
    
    trans1 = count_transitions(labels1)
    trans2 = count_transitions(labels2)
    print(f"Переключений в {name1}: {trans1}")
    print(f"Переключений в {name2}: {trans2}")
    
    print(f"\nКросс-таблица (первые 5 классов из {name1}):")
    top_classes = pd.Series(labels1).value_counts().head(5).index
    ct = pd.crosstab(df1['operation'], df2['operation'])
    print(ct.loc[top_classes])

if __name__ == '__main__':
    file_e = 'submission/candidate_E_state_points.csv'
    file_r = 'submission/candidate_R30_rules_smooth.csv'
    file_km = 'submission_kmeans_window.csv'
    
    compare_files(file_e, file_r, 'E_state', 'R30_rules')
    compare_files(file_e, file_km, 'E_state', 'KMeans_win')
    compare_files(file_r, file_km, 'R30_rules', 'KMeans_win') 