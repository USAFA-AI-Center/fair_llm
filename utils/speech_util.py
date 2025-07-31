import torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
import sounddevice as sd
from scipy.io.wavfile import write
import os
import pyttsx3
from datasets import Audio

class SpeechUtil:
    """
    A utility class for handling speech-to-text and text-to-speech functionality.
    """
    def __init__(self, model_name="openai/whisper-large-v3"):
        """
        Initializes the SpeechUtil class by loading the Whisper model and the text-to-speech engine.
        """
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_name, torch_dtype=self.torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
        )
        self.model.to(self.device)

        self.processor = AutoProcessor.from_pretrained(model_name)
        
        self.tts_engine = pyttsx3.init()

    def record_and_transcribe(self, duration=5, fs=16000):
        """
        Records audio from the microphone for a specified duration and transcribes it into text.

        Args:
            duration (int): The duration of the recording in seconds.
            fs (int): The sampling frequency.

        Returns:
            str: The transcribed text.
        """
        print("Recording...")
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
        sd.wait()  # Wait until recording is finished
        print("Recording finished.")

        temp_wav_file = "temp_recording.wav"
        write(temp_wav_file, fs, recording)

        try:
            # The whisper model expects a file path, so we need to save the recording first.
            # We can use the datasets library to easily load the audio file.
            audio_dataset = Audio(sampling_rate=16000)
            sample = audio_dataset.decode_example(audio_dataset.encode_example(temp_wav_file))["array"]
            
            inputs = self.processor(sample, return_tensors="pt", sampling_rate=16000)
            input_features = inputs.input_features.to(self.device, dtype=self.torch_dtype)

            generated_ids = self.model.generate(inputs=input_features)
            
            transcription = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return transcription
        finally:
            os.remove(temp_wav_file)

    def speak(self, text):
        """
        Converts the given text to speech.

        Args:
            text (str): The text to be spoken.
        """
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()
