

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from urllib.parse import quote
from collections import deque

import time
import threading
import asyncio
import io
import base64
import re

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import edge_tts
import speech_recognition as sr

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from recognizer import describe_gesture, train
from live_call import show_live_call


# НАСТРОЙКИ ПРИЛОЖЕНИЯ

st.set_page_config(
    page_title="SignAI — Общение без барьеров",
    page_icon="👋",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ДИЗАЙН SIGNAI

st.markdown("""
<style>
.stApp {
    background-color: #F5F7FC;
    color: #20243C;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #20243C !important;
    font-weight: 700;
}

p, label {
    color: #41465D;
}

.stButton > button {
    width: 100%;
    min-height: 52px;
    border-radius: 14px;
    font-weight: 600;
    border: 1px solid #DADDF0;
    background-color: #FFFFFF;
    color: #41465D;
}

.stButton > button[kind="primary"] {
    background-color: #6255D9;
    color: #FFFFFF !important;
    border: none;
}

.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    border-color: #6255D9;
    color: #6255D9;
}

.stButton > button[kind="primary"]:hover {
    background-color: #5143C4;
    color: #FFFFFF !important;




