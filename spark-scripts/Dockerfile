FROM swr.cn-north-4.myhuaweicloud.com/cloud-course-2023112466/pyspark:v9

USER root

COPY hadoop-huaweicloud-3.1.1-hw-45.jar /opt/spark/jars/

USER spark

WORKDIR /opt/spark/work

COPY data_cleaning.py /opt/spark/work/
COPY spark_analysis.py /opt/spark/work/
COPY spark_performance_only.py /opt/spark/work/