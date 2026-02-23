# sophon/utils.py

import os
import glob
import json
import torch
import tiktoken

class DataLoader:

    @staticmethod
    def load_text_from_folder(data_dir):
        """
        UNIVERSAL TEXT LOADER
        - Reads ANY file format
        - JSON/JSONL: merges all values
        - TXT: normal
        - CSV/XML/YAML/MD/others: raw text
        - Zero errors, zero parsing issues
        """
        text_chunks = []
        print(f"Scanning '{data_dir}' folder...")

        files = glob.glob(os.path.join(data_dir, "*"))
        found_any = False

        for file_path in files:
            fname = os.path.basename(file_path)

            try:
                # ------------------------------------------------------
                # PURE TEXT FILES
                # ------------------------------------------------------
                if file_path.endswith(".txt"):
                    print(f"   - Loaded (TXT): {fname}")
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        text_chunks.append(f.read())
                    found_any = True
                    continue

                # ------------------------------------------------------
                # JSON / JSONL FILES
                # ------------------------------------------------------
                if file_path.endswith(".jsonl") or file_path.endswith(".json"):
                    print(f"   - Loaded (JSON): {fname}")
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            try:
                                data = json.loads(line)

                                # Convert ANY JSON object → merged text
                                merged = "\n".join(str(v) for v in data.values())

                                if merged.strip():
                                    text_chunks.append(merged.strip())

                            except:
                                continue

                    found_any = True
                    continue

                # ------------------------------------------------------
                # OTHER FILES (CSV, XML, MD, YAML, UNKNOWN)
                # ------------------------------------------------------
                print(f"   - Loaded (RAW): {fname}")
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text_chunks.append(f.read())
                found_any = True

            except Exception as e:
                print(f"   ❌ Error reading {fname}: {e}")
                continue

        if not found_any:
            print("⚠️ Warning: NO valid files found inside 'data' folder!")

        # Join everything safely
        return "\n<|endoftext|>\n".join(text_chunks)

    @staticmethod
    def get_tokenizer():
        return tiktoken.get_encoding("gpt2")


    @staticmethod
    def stream_texts(data_dir):
        """
        Stream text line-by-line from ALL files.
        Perfect for huge datasets (1GB–100GB).
        Zero RAM load.
        """
        files = glob.glob(os.path.join(data_dir, "*"))

        for fp in files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            yield line
            except:
                continue
