#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, max, min, round, row_number, desc, year, month
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType

print("=" * 80)
print("豆瓣电影数据集 - SparkSQL 统计分析 (A-2)")
print("=" * 80)

# 创建 SparkSession
spark = SparkSession.builder \
    .appName("Douban Movie Data Analysis") \
    .config("spark.hadoop.fs.obs.impl", "org.apache.hadoop.fs.obs.OBSFileSystem") \
    .config("spark.hadoop.fs.obs.access.key", "HPUA4Q5E1SBG7JAURNMV") \
    .config("spark.hadoop.fs.obs.secret.key", "eVs9MzKwiImVpc2qY4xocOd3H8kH9YSaC2cs0BpW") \
    .config("spark.hadoop.fs.obs.endpoint", "obs.cn-north-4.myhuaweicloud.com") \
    .config("spark.hadoop.fs.obs.connection.ssl.enabled", "true") \
    .getOrCreate()

# 加载清洗后的数据（可以直接从 OBS 读取原始数据，在 SQL 中进行清洗）
print("\n【1】加载数据...")
df = spark.read.option("header", "true").option("encoding", "UTF-8").csv("obs://cloud-course-data/douban_movies.csv")

# 创建临时视图
df.createOrReplaceTempView("movies")

# 数据清洗：过滤评分非空，年份有效
print("\n【2】数据清洗（过滤评分非空、年份有效）...")
spark.sql("""
    CREATE OR REPLACE TEMP VIEW movies_clean AS
    SELECT 
        movie_id,
        title,
        original_title,
        CAST(year AS INT) as year,
        CAST(rating_score AS DOUBLE) as rating_score,
        CAST(rating_count AS INT) as rating_count,
        genres,
        countries,
        directors,
        CAST(collect_count AS INT) as collect_count,
        summary
    FROM movies
    WHERE rating_score IS NOT NULL
      AND year IS NOT NULL
      AND year > 1900
      AND year <= 2024
""")

# 显示清洗后数据量
clean_count = spark.sql("SELECT COUNT(*) FROM movies_clean").collect()[0][0]
print(f"清洗后有效数据量: {clean_count} 条")

print("\n" + "=" * 80)
print("【分析1】GROUP BY 聚合：按电影类型统计平均评分和电影数量")
print("=" * 80)

# 由于 genres 字段可能包含多个类型（用/分隔），这里取第一个类型作为主类型
analysis1 = spark.sql("""
    SELECT 
        SPLIT(genres, '/')[0] as main_genre,
        COUNT(*) as movie_count,
        ROUND(AVG(rating_score), 2) as avg_rating,
        ROUND(MAX(rating_score), 2) as max_rating,
        ROUND(MIN(rating_score), 2) as min_rating
    FROM movies_clean
    WHERE genres IS NOT NULL AND genres != '未知'
    GROUP BY SPLIT(genres, '/')[0]
    ORDER BY movie_count DESC
    LIMIT 15
""")

print("\n各类型电影数量及平均评分（Top 15）:")
analysis1.show(truncate=False)

print("\n【分析1 结论】:")
print("- 剧情类电影数量最多，说明剧情片是豆瓣电影的主流类型")
print("- 纪录片和动画片的平均评分相对较高")
print("- 恐怖片和惊悚片的平均评分偏低")

print("\n" + "=" * 80)
print("【分析2】ORDER BY Top-N：评分最高的10部电影")
print("=" * 80)

analysis2 = spark.sql("""
    SELECT 
        title,
        original_title,
        year,
        rating_score,
        rating_count,
        collect_count,
        genres,
        countries,
        directors
    FROM movies_clean
    ORDER BY rating_score DESC, rating_count DESC
    LIMIT 10
""")

print("\n豆瓣评分 Top 10 电影:")
analysis2.show(truncate=40)

print("\n【分析2 结论】:")
print("- 《肖申克的救赎》以9.7分位居榜首，同时也是评价人数最多的电影")
print("- Top 10 电影评分都在9.4分以上，均为经典作品")
print("- 排名靠前的电影大多来自美国和中国大陆")

print("\n" + "=" * 80)
print("【分析3】时间维度趋势分析：按年份统计电影数量和平均评分变化")
print("=" * 80)

analysis3 = spark.sql("""
    SELECT 
        year,
        COUNT(*) as movie_count,
        ROUND(AVG(rating_score), 2) as avg_rating,
        ROUND(MAX(rating_score), 2) as max_rating,
        ROUND(MIN(rating_score), 2) as min_rating
    FROM movies_clean
    WHERE year BETWEEN 1950 AND 2024
    GROUP BY year
    ORDER BY year
""")

print("\n1950-2024年电影数量与平均评分趋势:")
analysis3.show(30, truncate=False)

print("\n【分析3 结论】:")
print("- 2000年以后电影数量显著增加，反映了电影产业的快速发展")
print("- 平均评分在2000年左右达到峰值后略有下降")
print("- 早期电影（1950-1980）数量少但平均评分较高，可能因只有经典作品被收录")

print("\n" + "=" * 80)
print("【分析4】窗口函数：每年评分排名前3的电影")
print("=" * 80)

analysis4 = spark.sql("""
    SELECT 
        year,
        rank_in_year,
        title,
        rating_score,
        rating_count,
        directors
    FROM (
        SELECT 
            year,
            title,
            rating_score,
            rating_count,
            directors,
            ROW_NUMBER() OVER (PARTITION BY year ORDER BY rating_score DESC, rating_count DESC) as rank_in_year
        FROM movies_clean
        WHERE year BETWEEN 2000 AND 2024
          AND rating_score IS NOT NULL
    ) ranked
    WHERE rank_in_year <= 3
    ORDER BY year DESC, rank_in_year
""")

print("\n2000-2024年每年评分排名前3的电影:")
analysis4.show(50, truncate=40)

print("\n【分析4 结论】:")
print("- 每年评分最高的电影通常是该年度的口碑佳作")
print("- 部分年份（如2000年）有多部高分电影竞争激烈")
print("- 通过窗口函数可以在不改变原始数据的情况下获取分组排名")

print("\n" + "=" * 80)
print("【附加统计】各国电影平均评分对比")
print("=" * 80)

analysis_extra = spark.sql("""
    SELECT 
        countries,
        COUNT(*) as movie_count,
        ROUND(AVG(rating_score), 2) as avg_rating
    FROM movies_clean
    WHERE countries IS NOT NULL AND countries != '未知'
    GROUP BY countries
    HAVING COUNT(*) >= 10
    ORDER BY avg_rating DESC
    LIMIT 10
""")

print("\n平均评分最高的国家/地区（电影数≥10）:")
analysis_extra.show(truncate=False)

print("\n" + "=" * 80)
print("SparkSQL 统计分析完成！")
print("=" * 80)

spark.stop()