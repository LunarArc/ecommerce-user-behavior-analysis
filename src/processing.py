import pandas as pd
from datetime import datetime
import os

def load_and_clean_data(filepath, sample_frac=0.01, random_state=42):
    """
    加载并清洗 UserBehavior.csv 数据。
    默认采样 1%（约100万行），确保分析速度与代表性平衡。
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"数据文件 {filepath} 不存在，请先下载 UserBehavior.csv 到 data/ 目录")

    print("正在加载原始数据...")
    df = pd.read_csv(
        filepath,
        names=['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp'],
        dtype={
            'user_id': 'int64',
            'item_id': 'int64',
            'category_id': 'int64',
            'behavior_type': 'category'
        },
        low_memory=False
    )
    
    # 随机采样
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)
        print(f"采样完成，共 {len(df):,} 行")

    # 转换时间戳
    print("正在处理时间字段...")
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    
    # 过滤有效时间范围：2017-11-25 至 2017-12-03
    start = pd.Timestamp('2017-11-25 00:00:00')
    end = pd.Timestamp('2017-12-03 23:59:59')
    df = df[(df['timestamp'] >= start) & (df['timestamp'] <= end)].copy()
    
    # 去重
    original_len = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"去重完成，移除 {original_len - len(df)} 行重复数据")

    return df

def add_derived_features(df):
    """添加衍生字段"""
    print("正在添加衍生特征...")
    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    df['is_weekend'] = df['timestamp'].dt.dayofweek >= 5  # Saturday=5, Sunday=6

    # 用户首次/最后活跃日
    user_first = df.groupby('user_id')['date'].min()
    user_last = df.groupby('user_id')['date'].max()
    
    df = df.merge(user_first.rename('user_first_day'), on='user_id', how='left')
    df = df.merge(user_last.rename('user_last_day'), on='user_id', how='left')
    
    # 定义流失：最后两天（12/02 和 12/03）无行为 → 流失
    last_two_days = {pd.Timestamp('2017-12-02').date(), pd.Timestamp('2017-12-03').date()}
    df['is_churn'] = ~df['user_last_day'].isin(last_two_days)
    
    return df

def main():
    input_path = "./data/UserBehavior.csv"
    output_path = "./data/clean_user_behavior.parquet"
    
    df_raw = load_and_clean_data(input_path, sample_frac=0.01)
    df_clean = add_derived_features(df_raw)
    
    df_clean.to_parquet(output_path, index=False)
    print(f"清洗后数据已保存至: {output_path}")
    print(f"总用户数: {df_clean['user_id'].nunique():,}")
    print(f"总行为数: {len(df_clean):,}")

if __name__ == "__main__":
    main()