from fastapi import FastAPI
import uvicorn
from mysite.api import cifar100, cifar10, fation, vehicle, scene, trash

all_model_app = FastAPI()


all_model_app.include_router(cifar100.cifar100_router)
all_model_app.include_router(cifar10.cifar_router)
all_model_app.include_router(fation.fashion_router)
all_model_app.include_router(vehicle.vehicle_router)
all_model_app.include_router(scene.scene_router)
all_model_app.include_router(trash.trash_router)


if __name__ == '__main__':
    uvicorn.run(all_model_app, host='127.0.0.1', port=8001)

