FROM swr.cn-north-4.myhuaweicloud.com/cloud-course-2023112466/pyspark:v9

USER root

WORKDIR /app
COPY train.py /app/

# 安装 PyTorch CPU 版本（使用清华源加速）
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -i https://pypi.tuna.tsinghua.edu.cn/simple

CMD ["python", "/app/train.py"]