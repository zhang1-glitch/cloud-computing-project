#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, mean, stddev, min, max
from pyspark.sql.types import DoubleType

print("=" * 80)
print("豆瓣电影数据集 - 数据清洗 (A-1)")
print("=" * 80)

# 创建 SparkSession
spark = SparkSession.builder \
    .appName("Douban Movie Data Cleaning") \
    .config("spark.hadoop.fs.obs.impl", "org.apache.hadoop.fs.obs.OBSFileSystem") \
    .config("spark.hadoop.fs.obs.access.key", "HPUA4Q5E1SBG7JAURNMV") \
    .config("spark.hadoop.fs.obs.secret.key", "eVs9MzKwiImVpc2qY4xocOd3H8kH9YSaC2cs0BpW") \
    .config("spark.hadoop.fs.obs.endpoint", "obs.cn-north-4.myhuaweicloud.com") \
    .config("spark.hadoop.fs.obs.connection.ssl.enabled", "true") \
    .getOrCreate()

# ========== 1. 加载数据 ==========
print("\n【1】加载数据...")
df = spark.read.option("header", "true").option("encoding", "UTF-8").csv("obs://cloud-course-data/douban_movies.csv")

# ========== 2. 打印 Schema ==========
print("\n【2】DataFrame Schema:")
df.printSchema()

# ========== 3. 打印前5行 ==========
print("\n【3】前5行数据:")
df.show(5, truncate=80)

# ========== 4. 统计缺失值 ==========
print("\n【4】各字段缺失值统计:")
total_count = int(df.count())  # 转换为 int 类型
print(f"总行数: {total_count}")
print("-" * 60)

for col_name in df.columns:
    null_count = int(df.filter(col(col_name).isNull()).count())  # 转换为 int 类型
    null_pct = (null_count / total_count) * 100
    print(f"  {col_name}: 缺失 {null_count} 行 ({null_pct:.2f}%)")

# ========== 5. 缺失值处理 ==========
print("\n【5】缺失值处理:")

before_count = int(df.count())  # 转换为 int 类型

print("  策略1: 删除 rating_score 字段为空的行")
df_cleaned = df.filter(col("rating_score").isNotNull())

print("  策略2: 填充 year 字段缺失值为 0")
df_cleaned = df_cleaned.fillna({"year": "0"})

print("  策略3: 填充 genres 字段缺失值为 '未知'")
df_cleaned = df_cleaned.fillna({"genres": "未知"})

print("  策略4: 填充 countries 字段缺失值为 '未知'")
df_cleaned = df_cleaned.fillna({"countries": "未知"})

after_count = int(df_cleaned.count())  # 转换为 int 类型
print(f"\n  清洗前行数: {before_count}")
print(f"  清洗后行数: {after_count}")
print(f"  删除行数: {before_count - after_count}")
print(f"  保留比例: {(after_count / before_count) * 100:.2f}%")

# ========== 6. 基本统计信息 ==========
print("\n【6】各字段基本统计信息:")
print("-" * 60)

# 转换为数值类型
df_stats = df_cleaned.withColumn("year", col("year").cast(DoubleType())) \
                     .withColumn("rating_score", col("rating_score").cast(DoubleType())) \
                     .withColumn("rating_count", col("rating_count").cast(DoubleType())) \
                     .withColumn("collect_count", col("collect_count").cast(DoubleType()))

numeric_cols = ['year', 'rating_score', 'rating_count', 'collect_count']
for col_name in numeric_cols:
    stats = df_stats.select(
        mean(col_name).alias("mean"),
        stddev(col_name).alias("stddev"),
        min(col_name).alias("min"),
        max(col_name).alias("max")
    ).collect()[0]
    
    mean_val = stats['mean'] if stats['mean'] is not None else 0.0
    stddev_val = stats['stddev'] if stats['stddev'] is not None else 0.0
    min_val = stats['min'] if stats['min'] is not None else 0
    max_val = stats['max'] if stats['max'] is not None else 0
    
    print(f"  {col_name}: mean={float(mean_val):.2f}, stddev={float(stddev_val):.2f}, min={min_val}, max={max_val}")

print("\n  字符串字段唯一值数量:")
string_cols = ['genres', 'countries', 'directors']
for col_name in string_cols:
    distinct_count = int(df_cleaned.select(col_name).distinct().count())  # 转换为 int 类型
    print(f"  {col_name}: {distinct_count} 个唯一值")

print("\n" + "=" * 80)
print("数据清洗完成！")
print("=" * 80)

print("\n清洗后数据示例（前5行）:")
df_cleaned.show(5, truncate=60)

# 停止 SparkSession
spark.stop()