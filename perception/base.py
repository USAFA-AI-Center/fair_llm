"""
Base class for perception modules that preprocess user input.
"""
from abc import ABC, abstractmethod


class AbstractPerception(ABC):
    @abstractmethod
    def process(self, raw_input):
        pass

# MODULE GOAL: This module is responsible for ingesting, preprocessing, and structuring data from many sources
#      eg. user queries, documents for RAG, streaming data, sensor inputs, and multimodal inputs

# TODO::DESIGN::
#   Pluggable architecture for data loaders and connectors
#       ingest: PDF, CSV, HTML, JSON, APIs, databases
#   Transform that data into a standardized internal representation
#       Create an abstract "document" class where all processed data is stored
#   explore into LlamaHub

#   TODO::COMPONENTS:
#       Data Loaders/connectors: wide range of connectors, inspired by LLamaHub
#       Text/Data Extractors: pulling content from various structured and unstructured formats
#       Preprocessing Pipelines: Configurable steps for data cleaning, normalizations, chunking
#       Multi-modal data handlers: components designed to process and represent image, audio, and video data

# MODULES OVERALL ROLE: gather and structure raw data, making it ready for cognitive processing or memory storage
