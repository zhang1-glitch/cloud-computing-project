#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import pandas as pd
import s3fs
from pyspark.sql import SparkSession

print("=" * 80)
print("A-3 性能对比与 Amdahl 分析")
print("=" * 80)

# OBS 配置（兼容 S3）
OBS_ENDPOINT = "obs.cn-north-4.myhuaweicloud.com"
ACCESS_KEY = "HPUA4Q5E1SBG7JAURNMV"
SECRET_KEY = "eVs9MzKwiImVpc2qY4xocOd3H8kH9YSaC2cs0BpW"
BUCKET = "cloud-course-data"
FILE_KEY = "douban_movies.csv"
OBS_PATH = f"s3://{BUCKET}/{FILE_KEY}"

# ========== 1. Pandas 单机版本（从 OBS 读取）==========
print("\n【1】Pandas 单机版本 - 从 OBS 读取数据")
print("-" * 60)

# 配置 s3fs 访问 OBS
fs = s3fs.S3FileSystem(
    key=ACCESS_KEY,
    secret=SECRET_KEY,
    client_kwargs={'endpoint_url': f'https://{OBS_ENDPOINT}'}
)

start_time = time.time()

# 从 OBS 读取 CSV
with fs.open(OBS_PATH, 'rb') as f:
    df_pandas = pd.read_csv(f, encoding='utf-8')

load_time = time.time() - start_time
print(f"数据加载耗时: {load_time:.2f} 秒")

# 数据清洗
start_time = time.time()
df_pandas_clean = df_pandas.dropna(subset=['rating_score'])
df_pandas_clean = df_pandas_clean[df_pandas_clean['year'].notna()]
df_pandas_clean = df_pandas_clean[(df_pandas_clean['year'] >= 1950) & (df_pandas_clean['year'] <= 2024)]

# 按年份分组统计
result_pandas = df_pandas_clean.groupby('year').agg(
    movie_count=('rating_score', 'count'),
    avg_rating=('rating_score', 'mean')
).reset_index()

result_pandas['avg_rating'] = result_pandas['avg_rating'].round(2)
pandas_time = time.time() - start_time

print(f"Pandas 处理耗时: {pandas_time:.2f} 秒")
print(f"处理数据量: {len(df_pandas_clean)} 条")
print(f"结果行数: {len(result_pandas)}")

# ========== 2. Spark 1 Executor 版本 ==========
print("\n【2】Spark 1 Executor - 按年份统计")
print("-" * 60)

spark1 = SparkSession.builder \
    .appName("Perf Test - 1 Executor") \
    .config("spark.hadoop.fs.obs.impl", "org.apache.hadoop.fs.obs.OBSFileSystem") \
    .config("spark.hadoop.fs.obs.access.key", ACCESS_KEY) \
    .config("spark.hadoop.fs.obs.secret.key", SECRET_KEY) \
    .config("spark.hadoop.fs.obs.endpoint", OBS_ENDPOINT) \
    .config("spark.executor.instances", "1") \
    .getOrCreate()

start_time = time.time()
df_spark = spark1.read.option("header", "true").csv(f"obs://{BUCKET}/{FILE_KEY}")
df_spark.createOrReplaceTempView("movies")

result_spark1 = spark1.sql("""
    SELECT 
        CAST(year AS INT) as year,
        COUNT(*) as movie_count,
        ROUND(AVG(CAST(rating_score AS DOUBLE)), 2) as avg_rating
    FROM movies
    WHERE rating_score IS NOT NULL AND year IS NOT NULL
      AND CAST(year AS INT) BETWEEN 1950 AND 2024
    GROUP BY CAST(year AS INT)
    ORDER BY year
""")

row_count = result_spark1.count()
spark1_time = time.time() - start_time

print(f"Spark (1 executor) 耗时: {spark1_time:.2f} 秒")
spark1.stop()

# ========== 3. Spark 2 Executors 版本 ==========
print("\n【3】Spark 2 Executors - 按年份统计")
print("-" * 60)

spark2 = SparkSession.builder \
    .appName("Perf Test - 2 Executors") \
    .config("spark.hadoop.fs.obs.impl", "org.apache.hadoop.fs.obs.OBSFileSystem") \
    .config("spark.hadoop.fs.obs.access.key", ACCESS_KEY) \
    .config("spark.hadoop.fs.obs.secret.key", SECRET_KEY) \
    .config("spark.hadoop.fs.obs.endpoint", OBS_ENDPOINT) \
    .config("spark.executor.instances", "2") \
    .getOrCreate()

start_time = time.time()
df_spark2 = spark2.read.option("header", "true").csv(f"obs://{BUCKET}/{FILE_KEY}")
df_spark2.createOrReplaceTempView("movies")

result_spark2 = spark2.sql("""
    SELECT 
        CAST(year AS INT) as year,
        COUNT(*) as movie_count,
        ROUND(AVG(CAST(rating_score AS DOUBLE)), 2) as avg_rating
    FROM movies
    WHERE rating_score IS NOT NULL AND year IS NOT NULL
      AND CAST(year AS INT) BETWEEN 1950 AND 2024
    GROUP BY CAST(year AS INT)
    ORDER BY year
""")

result_spark2.count()
spark2_time = time.time() - start_time

print(f"Spark (2 executors) 耗时: {spark2_time:.2f} 秒")
spark2.stop()

# ========== 4. 性能对比 ==========
print("\n" + "=" * 80)
print("【4】性能对比结果")
print("=" * 80)

print("\n执行时间对比表:")
print("-" * 60)
print(f"| 方法                    | 执行时间 (秒) | 加速比 |")
print(f"|------------------------|---------------|--------|")
print(f"| Pandas (单机)           | {pandas_time:.2f}           | 1.00   |")
print(f"| Spark (1 executor)      | {spark1_time:.2f}           | {pandas_time/spark1_time:.2f}   |")
print(f"| Spark (2 executors)     | {spark2_time:.2f}           | {pandas_time/spark2_time:.2f}   |")

# Amdahl 分析
speedup_2 = spark1_time / spark2_time
f = 2 * (speedup_2 - 1) / speedup_2 if speedup_2 > 1 else 0

print(f"\nAmdahl 定律分析:")
print("-" * 60)
print(f"实测 1->2 加速比: {speedup_2:.2f}")
print(f"估算可并行比例 f: {f:.2f} ({f*100:.0f}%)")
print(f"估算串行比例: {(1-f):.2f} ({(1-f)*100:.0f}%)")

print("\n" + "=" * 80)
print("加速比未达到线性的原因分析:")
print("=" * 80)
print("1. 任务启动开销：Spark 作业启动、调度、资源申请等串行开销")
print("2. 数据序列化开销：跨 executor 传输数据需要序列化/反序列化")
print("3. 网络通信开销：Executor 之间的 shuffle 操作存在网络延迟")
print("4. 数据倾斜：部分分区数据量大，导致负载不均")
print("5. Amdahl 定律限制：串行部分无法并行化")
print("=" * 80)