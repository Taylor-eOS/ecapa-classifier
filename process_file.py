import os
import sys
import shutil
import torch
from pydub import AudioSegment
from main import infer_sequence, get_model, get_matching_file, get_filename
from utils import CLASSES
from settings import CHUNK_LENGTH_MS, KEEP_CHUNKS

def convert_to_wav(input_path):
    if input_path.lower().endswith('.mp3'):
        audio = AudioSegment.from_mp3(input_path)
        wav_path = os.path.splitext(input_path)[0] + '.wav'
        audio.export(wav_path, format='wav')
        return wav_path
    return input_path

def split_audio(file_path, chunk_length_ms=CHUNK_LENGTH_MS, output_folder='chunks'):
    audio = AudioSegment.from_wav(file_path)
    os.makedirs(output_folder, exist_ok=True)
    chunks = []
    num_chunks = len(audio) // chunk_length_ms
    for i in range(num_chunks):
        start = i * chunk_length_ms
        chunk = audio[start:start + chunk_length_ms]
        chunk_path = os.path.join(output_folder, f'chunk_{i+1:04d}.wav')
        chunk.export(chunk_path, format='wav')
        chunks.append(chunk_path)
    return chunks, len(audio)

def print_timestamps(predictions, chunk_length_ms, total_length_ms):
    boundary_points_sec = []
    for i in range(1, len(predictions)):
        if predictions[i] != predictions[i - 1]:
            boundary = i * chunk_length_ms / 1000
            boundary_points_sec.append(boundary)
    if boundary_points_sec and boundary_points_sec[0] == 0:
        boundary_points_sec = boundary_points_sec[1:]
    if boundary_points_sec and boundary_points_sec[-1] == total_length_ms / 1000:
        boundary_points_sec = boundary_points_sec[:-1]
    print(' '.join(str(int(round(x))) for x in boundary_points_sec))

def main_process(input_file):
    base = os.path.splitext(os.path.basename(input_file))[0]
    output_folder = os.path.join('chunks', base)
    wav_file = convert_to_wav(input_file)
    chunks, total_length_ms = split_audio(wav_file, output_folder=output_folder)
    if not chunks:
        print("No complete chunks produced — file may be too short.")
        return
    model = get_model(get_matching_file(get_filename))
    predictions, probabilities = infer_sequence(model, chunks)
    print(f'Predictions: {"".join(predictions)}')
    final_chunks = [chunks[i] for i, label in enumerate(predictions) if label == 'B']
    combined = AudioSegment.empty()
    for chunk_path in final_chunks:
        combined += AudioSegment.from_wav(chunk_path)
    output_path = os.path.splitext(input_file)[0] + '_cut.wav'
    combined.export(output_path, format='wav')
    print(f'Output written to {output_path}')
    print_timestamps(predictions, CHUNK_LENGTH_MS, total_length_ms)
    if not KEEP_CHUNKS:
        shutil.rmtree('chunks')

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python process_file.py <input_file>")
        sys.exit(1)
    main_process(sys.argv[1])

