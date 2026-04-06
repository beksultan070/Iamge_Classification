import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from mysite.frontend. cifar100_front import check_cifar100
from mysite.frontend. cifar10_front import check_cifar10
from mysite.frontend. fation_front import check_fashion
from mysite.frontend. vehicle_front import check_vehicle
from mysite.frontend. scene_front import check_scene
from mysite.frontend. trash_front import check_trash


with st.sidebar:
    name = st.radio('Pytorch models:', ['Info','Cifar100', 'Cifar10', 'Fashion', 'Vehicle',
                                        'Scene', 'Trash'])


if name == 'Info':
    st.title('Welcome')

    st.text('Cifar100 -- Image Classification')
    st.text("Fashion - clothes Classification")
    st.text("CIFAR10 - Image Classification")
    st.text("Vehicle - Image Classification")
    st.text("Scene - Image Classification")
    st.text("Trash - Image Classification")





elif name == 'Cifar100':
    check_cifar100()



elif name == "Cifar10":
    check_cifar10()


elif name == "Fashion":
    check_fashion()


elif name == "Vehicle":
    check_vehicle()


elif name == "Scene":
    check_scene()


elif name == "Trash":
    check_trash()


