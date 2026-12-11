# Workspace

保存数据到该目录下，并将目录挂载到镜像中进行使用。

## 运行镜像
运行镜像，并挂载本目录到镜像中
```shell
docker run -it --gpus all -v ./workspace:/workspace patchcore_env
```

## 训练
修改train.sh参数，并开始训练
```shell
./train.sh
```

## 验证
修改eval.sh参数，并开始验证
```shell
./eval.sh
```
