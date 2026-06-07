import time
import pandas as pd

print("=" * 60)
print("Pandas 单机性能测试 - A-3")
print("=" * 60)

csv_path = "D:/2026年上半学期课程/云计算课程/新课程设计/douban_movies.csv"

print(f"\n数据文件: {csv_path}")

# 记录开始时间
start_time = time.time()

# 读取CSV
print("正在读取数据...")
df = pd.read_csv(csv_path, encoding='utf-8')
print(f"原始数据量: {len(df)} 条")

# 数据清洗（与 A-2 分析3 保持一致）
print("正在清洗数据...")
df_clean = df.dropna(subset=['rating_score'])
df_clean = df_clean[df_clean['year'].notna()]
df_clean = df_clean[(df_clean['year'] >= 1950) & (df_clean['year'] <= 2024)]
print(f"清洗后数据量: {len(df_clean)} 条")

# 按年份分组统计
print("正在执行分组统计...")
result = df_clean.groupby('year').agg(
    movie_count=('rating_score', 'count'),
    avg_rating=('rating_score', 'mean')
).reset_index()

result['avg_rating'] = result['avg_rating'].round(2)

# 计算耗时
elapsed_time = time.time() - start_time

print("\n" + "=" * 60)
print("Pandas 测试结果")
print("=" * 60)
print(f"执行时间: {elapsed_time:.2f} 秒")
print(f"结果行数: {len(result)}")
print(f"\n前10行结果预览:")
print(result.head(10).to_string(index=False))

print("\n" + "=" * 60)
print("Pandas 测试完成！")