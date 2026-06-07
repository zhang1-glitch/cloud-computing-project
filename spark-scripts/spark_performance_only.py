#!/usr/bin/env python3
import time
from pyspark.sql import SparkSession

print("=" * 60)
print("Spark 性能测试（强制并行）")
print("=" * 60)

spark = SparkSession.builder \
    .appName("Spark Performance Test") \
    .config("spark.hadoop.fs.obs.impl", "org.apache.hadoop.fs.obs.OBSFileSystem") \
    .config("spark.hadoop.fs.obs.access.key", "HPUA4Q5E1SBG7JAURNMV") \
    .config("spark.hadoop.fs.obs.secret.key", "eVs9MzKwiImVpc2qY4xocOd3H8kH9YSaC2cs0BpW") \
    .config("spark.hadoop.fs.obs.endpoint", "obs.cn-north-4.myhuaweicloud.com") \
    .getOrCreate()

# 获取 executor 数量
executor_num = int(spark.sparkContext.getConf().get("spark.executor.instances", "1"))
print(f"Executor 数量: {executor_num}")

# 强制设置并行度
spark.conf.set("spark.sql.shuffle.partitions", str(executor_num * 4))

start = time.time()

# 读取数据
df = spark.read.option("header", "true").csv("obs://cloud-course-data/douban_movies.csv")

# 关键：强制重新分区，让多个 executor 真正并行
df = df.repartition(executor_num * 2)
print(f"数据分区数: {df.rdd.getNumPartitions()}")

df.createOrReplaceTempView("movies")

# 执行查询
result = spark.sql("""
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

# 触发计算
row_count = result.count()
elapsed = time.time() - start

print(f"\n执行时间: {elapsed:.2f} 秒")
print(f"结果行数: {row_count}")

spark.stop()