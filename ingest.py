"""
ingest.py — Part 1: AI Sound Effects Recognition, Tagging & Lossless Ingest Pipeline

Scans a source folder for raw `.wav` files, classifies each sound locally using
LAION-CLAP (`laion/clap-htsat-unfused`) zero-shot audio-text matching, losslessly
copies the original `.wav` via `shutil.copy2` into `<library_dir>/<Category>/`,
writes RIFF INFO / BWF metadata into the copied header without altering PCM audio,
and indexes everything into `<library_dir>/sfx_library.db` (SQLite + FTS5).

Usage:
    python ingest.py "C:/Raw_SFX" "D:/SFX_Library"
    python ingest.py "C:/Raw_SFX" "//NAS/Media/SFX_Library" --dry-run
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor

from database import (
    SFXDatabase,
    compute_sha256,
    get_wav_info,
    write_wav_metadata,
)

DEFAULT_MODEL_ID = "laion/clap-htsat-unfused"
CLAP_SAMPLE_RATE = 48000
MAX_ANALYSIS_SECONDS = 12.0


@dataclass(frozen=True)
class SFXPrompt:
    """A zero-shot CLAP prompt mapped to a broad category, clean name, and tags."""

    category: str
    clean_name: str
    prompt_text: str
    tags: Tuple[str, ...]


# Rich curated sound-effects vocabulary across 10 broad production categories
SFX_VOCABULARY: List[SFXPrompt] = [
    # Impacts
    SFXPrompt("Impacts", "Heavy_Metal_Crash", "heavy metal crash and loud metallic impact", ("metal", "crash", "impact", "clang", "heavy")),
    SFXPrompt("Impacts", "Deep_Sub_Boom", "deep cinematic sub bass boom impact", ("boom", "sub", "cinematic", "bass", "hit")),
    SFXPrompt("Impacts", "Wood_Break_Snap", "wood cracking snapping and breaking impact", ("wood", "crack", "snap", "break", "splinter")),
    SFXPrompt("Impacts", "Glass_Shatter", "glass breaking and shattering into pieces", ("glass", "shatter", "break", "crash")),
    SFXPrompt("Impacts", "Stone_Rock_Thud", "heavy rock or stone thud hitting the ground", ("rock", "stone", "thud", "heavy", "drop")),
    SFXPrompt("Impacts", "Door_Slam_Shut", "heavy wooden or metal door slamming shut", ("door", "slam", "shut", "bang")),
    SFXPrompt("Impacts", "Punch_Body_Hit", "hard punch body hit impact", ("punch", "hit", "fight", "thud", "body")),
    SFXPrompt("Impacts", "Whoosh_Hit_Transition", "fast cinematic whoosh into a sharp impact", ("whoosh", "transition", "trailer", "hit")),
    # Foley
    SFXPrompt("Foley", "Footsteps_Concrete", "footsteps walking on hard concrete or pavement", ("footsteps", "walk", "concrete", "steps")),
    SFXPrompt("Foley", "Footsteps_Gravel", "footsteps walking on gravel or dirt", ("footsteps", "gravel", "dirt", "crunch")),
    SFXPrompt("Foley", "Cloth_Rustle_Movement", "fabric and cloth rustling movement foley", ("cloth", "fabric", "rustle", "clothing")),
    SFXPrompt("Foley", "Paper_Page_Turn", "paper rustling and turning book pages", ("paper", "page", "book", "rustle")),
    SFXPrompt("Foley", "Keys_Metal_Jingle", "metallic keys jingling and clinking", ("keys", "metal", "jingle", "clink")),
    SFXPrompt("Foley", "Door_Creak_Open", "wooden door creaking and opening slowly", ("door", "creak", "squeak", "open")),
    SFXPrompt("Foley", "Water_Splash_Pour", "water splashing or pouring into a container", ("water", "splash", "pour", "liquid")),
    SFXPrompt("Foley", "Keyboard_Typing", "mechanical computer keyboard typing clicks", ("keyboard", "typing", "clicks", "office")),
    # Nature
    SFXPrompt("Nature", "Rain_Heavy_Downpour", "heavy rain falling outside", ("rain", "storm", "weather", "water")),
    SFXPrompt("Nature", "Thunder_Rumble_Crack", "loud thunderclap and deep storm rumble", ("thunder", "storm", "lightning", "rumble")),
    SFXPrompt("Nature", "Wind_Howling_Gust", "strong wind howling and blowing gusts", ("wind", "gust", "breeze", "weather")),
    SFXPrompt("Nature", "Ocean_Waves_Shore", "ocean waves crashing on a sandy shore", ("ocean", "waves", "sea", "surf", "water")),
    SFXPrompt("Nature", "Fire_Crackling_Campfire", "wood fire crackling and burning", ("fire", "campfire", "crackle", "flames")),
    SFXPrompt("Nature", "River_Stream_Flow", "babbling brook and flowing river stream", ("river", "stream", "creek", "water")),
    SFXPrompt("Nature", "Forest_Leaves_Rustle", "wind rustling through tree leaves in a forest", ("forest", "leaves", "trees", "nature")),
    # Vehicles
    SFXPrompt("Vehicles", "Car_Engine_Rev", "car engine starting and revving aggressively", ("car", "engine", "rev", "automotive")),
    SFXPrompt("Vehicles", "Car_Pass_By", "fast car driving and passing by with doppler", ("car", "passby", "traffic", "road")),
    SFXPrompt("Vehicles", "Motorcycle_Throttle", "motorcycle engine accelerating and roaring", ("motorcycle", "bike", "engine", "throttle")),
    SFXPrompt("Vehicles", "Helicopter_Rotor_Blades", "helicopter rotor blades chopping in flight", ("helicopter", "chopper", "rotor", "aircraft")),
    SFXPrompt("Vehicles", "Jet_Airplane_Flyby", "commercial or fighter jet airplane flying overhead", ("jet", "airplane", "flyby", "aircraft")),
    SFXPrompt("Vehicles", "Train_Rail_Clatter", "train moving on railroad tracks with horn", ("train", "rail", "locomotive", "tracks")),
    SFXPrompt("Vehicles", "Tire_Screech_Skid", "car tires screeching and skidding on asphalt", ("tires", "screech", "skid", "drift")),
    # UI
    SFXPrompt("UI", "Digital_Click_Tap", "clean minimal digital user interface click", ("ui", "click", "button", "interface", "tap")),
    SFXPrompt("UI", "Notification_Chime", "soft pleasant digital notification chime", ("ui", "notification", "chime", "alert")),
    SFXPrompt("UI", "Error_Buzz_Alert", "short digital error beep or alert tone", ("ui", "error", "beep", "alert", "buzz")),
    SFXPrompt("UI", "Success_Confirm_Tone", "positive UI confirmation chime", ("ui", "success", "confirm", "chime")),
    SFXPrompt("UI", "Swipe_Swoosh_Menu", "fast clean UI menu swipe swoosh", ("ui", "swipe", "swoosh", "menu")),
    SFXPrompt("UI", "Camera_Shutter_Snap", "camera shutter click and mechanical snap", ("camera", "shutter", "snap", "photo")),
    # SciFi
    SFXPrompt("SciFi", "Laser_Blaster_Zap", "sci-fi laser gun blaster pew zap", ("scifi", "laser", "blaster", "zap", "energy")),
    SFXPrompt("SciFi", "Spaceship_Engine_Hum", "futuristic spaceship engine low hum drone", ("scifi", "spaceship", "hum", "drone", "engine")),
    SFXPrompt("SciFi", "Cyber_Glitch_Static", "digital glitch stutter and electronic static", ("scifi", "glitch", "digital", "static", "cyber")),
    SFXPrompt("SciFi", "Forcefield_Energy_Pulse", "futuristic energy shield or power up pulse", ("scifi", "energy", "powerup", "shield", "synth")),
    SFXPrompt("SciFi", "Teleport_Warp_Whoosh", "sci-fi teleportation warp whoosh effect", ("scifi", "teleport", "warp", "whoosh")),
    SFXPrompt("SciFi", "Robot_Servo_Whir", "robotic mechanical servo motor movement", ("scifi", "robot", "servo", "mechanical")),
    # Ambience
    SFXPrompt("Ambience", "City_Traffic_Roomtone", "distant city street traffic ambience", ("ambience", "city", "traffic", "urban")),
    SFXPrompt("Ambience", "Crowd_Chatter_Cafe", "people talking crowd murmur in a cafe or hall", ("ambience", "crowd", "chatter", "walla", "cafe")),
    SFXPrompt("Ambience", "Interior_Room_Tone", "quiet indoor room tone air conditioning hum", ("ambience", "roomtone", "indoor", "hvac")),
    SFXPrompt("Ambience", "Dark_Drone_Atmosphere", "dark ominous atmospheric drone pad", ("ambience", "dark", "drone", "horror", "atmosphere")),
    SFXPrompt("Ambience", "Night_Crickets_Outdoor", "nighttime outdoor crickets and insects chirping", ("ambience", "night", "crickets", "outdoor")),
    # Weapons
    SFXPrompt("Weapons", "Gunshot_Rifle_Crack", "loud rifle or pistol gunshot crack", ("gunshot", "gun", "rifle", "shot", "weapon")),
    SFXPrompt("Weapons", "Shotgun_Pump_Blast", "heavy shotgun blast and pump action", ("shotgun", "blast", "gun", "weapon")),
    SFXPrompt("Weapons", "Sword_Blade_Slash", "metal sword unsheathing and sharp blade slash", ("sword", "blade", "slash", "metal", "weapon")),
    SFXPrompt("Weapons", "Arrow_Bow_Twang", "bowstring twang and arrow flying whoosh", ("arrow", "bow", "twang", "whoosh")),
    SFXPrompt("Weapons", "Explosion_Blast_Debris", "massive explosion blast with falling debris", ("explosion", "blast", "boom", "debris")),
    SFXPrompt("Weapons", "Gun_Reload_Click", "metallic firearm magazine reload and cocking", ("reload", "gun", "cocking", "metal")),
    # Animals
    SFXPrompt("Animals", "Dog_Bark_Growl", "dog barking and growling", ("dog", "bark", "growl", "animal")),
    SFXPrompt("Animals", "Cat_Meow_Hiss", "cat meowing or hissing", ("cat", "meow", "animal", "pet")),
    SFXPrompt("Animals", "Birds_Chirping_Morning", "songbirds chirping and tweeting", ("birds", "chirp", "tweet", "morning")),
    SFXPrompt("Animals", "Crow_Raven_Caw", "crow or raven cawing loudly", ("crow", "raven", "bird", "caw")),
    SFXPrompt("Animals", "Horse_Gallop_Neigh", "horse neighing and hooves galloping", ("horse", "gallop", "hooves", "neigh")),
    SFXPrompt("Animals", "Lion_Monster_Roar", "deep fierce lion or beast roar", ("roar", "lion", "monster", "beast")),
    # Human
    SFXPrompt("Human", "Crowd_Applause_Clap", "audience clapping and applause", ("applause", "clapping", "crowd", "human")),
    SFXPrompt("Human", "Laughter_Chuckle", "person laughing and chuckling", ("laugh", "laughter", "voice", "human")),
    SFXPrompt("Human", "Scream_Shout_Effort", "human shout scream or vocal effort", ("scream", "shout", "voice", "human")),
    SFXPrompt("Human", "Cough_Sneeze_Breath", "human coughing breathing or sighing", ("breath", "cough", "sigh", "human")),
    SFXPrompt("Human", "Heartbeat_Thump_Pulse", "steady rhythmic human heartbeat thumping", ("heartbeat", "pulse", "thump", "body")),
]


class CLAPClassifier:
    """Local zero-shot audio classifier powered by LAION-CLAP."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

        # Pre-compute normalized text embeddings for the entire SFX vocabulary
        prompt_texts = [p.prompt_text for p in SFX_VOCABULARY]
        text_inputs = self.processor(
            text=prompt_texts, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            text_feats = self.model.get_text_features(**text_inputs)
            self.text_embeds = torch.nn.functional.normalize(text_feats, dim=-1)

    @staticmethod
    def _load_audio_for_model(wav_path: Path) -> np.ndarray:
        """
        Read audio in memory, convert to mono, and resample to 48 kHz for CLAP.
        Never modifies the source file on disk.
        """
        info = sf.info(str(wav_path))
        max_frames = int(info.samplerate * MAX_ANALYSIS_SECONDS)
        audio, sr = sf.read(str(wav_path), frames=max_frames, dtype="float32", always_2d=True)
        # Mix down to mono
        mono = np.mean(audio, axis=1)
        if mono.size == 0:
            mono = np.zeros(CLAP_SAMPLE_RATE, dtype=np.float32)
        # Resample to 48 kHz if needed
        if sr != CLAP_SAMPLE_RATE:
            gcd = np.gcd(int(sr), CLAP_SAMPLE_RATE)
            up = CLAP_SAMPLE_RATE // gcd
            down = int(sr) // gcd
            mono = resample_poly(mono, up, down).astype(np.float32)
        return mono

    def classify(self, wav_path: Path, top_k: int = 3) -> Tuple[str, str, str, List[str]]:
        """
        Classify a `.wav` file against `SFX_VOCABULARY`.

        Returns:
            `(category, clean_stem, ai_description, tags_list)`
        """
        mono = self._load_audio_for_model(wav_path)
        audio_inputs = self.processor(
            audios=mono,
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            audio_feats = self.model.get_audio_features(**audio_inputs)
            audio_embed = torch.nn.functional.normalize(audio_feats, dim=-1)
            similarities = (audio_embed @ self.text_embeds.T).squeeze(0)

        top_indices = torch.topk(similarities, k=min(top_k, len(SFX_VOCABULARY))).indices.tolist()
        best = SFX_VOCABULARY[top_indices[0]]

        # Combine tags from top-k predictions while preserving order and uniqueness
        tag_set: List[str] = []
        seen = set()
        for idx in top_indices:
            p = SFX_VOCABULARY[idx]
            for t in (p.category.lower(), *p.tags):
                if t not in seen:
                    seen.add(t)
                    tag_set.append(t)

        ai_description = best.prompt_text.capitalize()
        return best.category, best.clean_name, ai_description, tag_set


def _sanitize_name(name: str) -> str:
    """Ensure filename components are filesystem-safe."""
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")


def _next_available_path(target_dir: Path, category: str, clean_name: str) -> Path:
    """
    Generate a collision-free filename like `Impacts_Heavy_Metal_Crash_001.wav`.
    """
    base = f"{_sanitize_name(category)}_{_sanitize_name(clean_name)}"
    counter = 1
    while True:
        candidate = target_dir / f"{base}_{counter:03d}.wav"
        if not candidate.exists():
            return candidate
        counter += 1


def discover_wav_files(source_dir: Path, recursive: bool = True) -> List[Path]:
    """Find all `.wav` files (case-insensitive) in `source_dir`."""
    pattern = "**/*" if recursive else "*"
    files = [
        p
        for p in source_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() == ".wav"
    ]
    return sorted(files)


def run_ingest(
    source_dir: Path,
    library_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    recursive: bool = True,
    dry_run: bool = False,
    skip_metadata: bool = False,
    device: str | None = None,
) -> Dict[str, int]:
    """Execute the full AI ingest pipeline and return summary statistics."""
    source_dir = source_dir.resolve()
    library_dir = library_dir.resolve()

    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    wav_files = discover_wav_files(source_dir, recursive=recursive)
    stats = {"total": len(wav_files), "imported": 0, "skipped_dup": 0, "errors": 0}

    if not wav_files:
        logging.warning("No .wav files found in %s", source_dir)
        return stats

    db = SFXDatabase(library_dir)
    logging.info("Loading AI model (%s)...", model_id)
    classifier = CLAPClassifier(model_id=model_id, device=device)
    logging.info("Model ready on %s. Processing %d files...", classifier.device, len(wav_files))

    try:
        for src_path in tqdm(wav_files, desc="Ingesting SFX", unit="file"):
            try:
                file_hash = compute_sha256(src_path)
                if db.hash_exists(file_hash):
                    stats["skipped_dup"] += 1
                    continue

                duration_sec, sample_rate, bit_depth, channels = get_wav_info(src_path)
                category, clean_name, ai_desc, tags_list = classifier.classify(src_path)

                # Add channel/format descriptor tags
                ch_tag = "mono" if channels == 1 else ("stereo" if channels == 2 else f"{channels}ch")
                if ch_tag not in tags_list:
                    tags_list.append(ch_tag)
                tags_str = ", ".join(tags_list)

                dest_folder = library_dir / category
                if not dry_run:
                    dest_folder.mkdir(parents=True, exist_ok=True)
                    dest_path = _next_available_path(dest_folder, category, clean_name)

                    # 100% lossless copy preserving original timestamps & audio quality
                    shutil.copy2(src_path, dest_path)

                    # Embed RIFF INFO / BWF metadata without altering PCM audio data
                    if not skip_metadata:
                        write_wav_metadata(
                            wav_path=dest_path,
                            title=dest_path.stem,
                            description=ai_desc,
                            tags=tags_str,
                            category=category,
                        )

                    rel_path = dest_path.relative_to(library_dir).as_posix()
                    db.insert_sound(
                        relative_path=rel_path,
                        filename=dest_path.name,
                        category=category,
                        ai_description=ai_desc,
                        tags=tags_str,
                        duration_sec=duration_sec,
                        sample_rate=sample_rate,
                        bit_depth=bit_depth,
                        channels=channels,
                        file_hash=file_hash,
                    )
                else:
                    tqdm.write(f"[DRY-RUN] {src_path.name} -> {category}/{category}_{clean_name}_001.wav ({tags_str})")

                stats["imported"] += 1
            except Exception as exc:
                stats["errors"] += 1
                logging.error("Failed to process %s: %s", src_path, exc)
    finally:
        db.close()

    return stats


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Part 1: AI Sound Effects Recognition, Tagging & Lossless Ingest Pipeline"
    )
    parser.add_argument("source_dir", type=Path, help="Folder containing messy raw .wav files")
    parser.add_argument("library_dir", type=Path, help="Target structured library folder (local or mounted NAS)")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"Hugging Face CLAP model (default: {DEFAULT_MODEL_ID})")
    parser.add_argument("--no-recursive", action="store_true", help="Only scan top-level of source_dir")
    parser.add_argument("--dry-run", action="store_true", help="Classify and print actions without copying or writing DB")
    parser.add_argument("--skip-metadata", action="store_true", help="Skip writing RIFF INFO/BWF chunks to copied WAVs")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"], help="Force compute device")

    args = parser.parse_args()
    stats = run_ingest(
        source_dir=args.source_dir,
        library_dir=args.library_dir,
        model_id=args.model,
        recursive=not args.no_recursive,
        dry_run=args.dry_run,
        skip_metadata=args.skip_metadata,
        device=args.device,
    )

    print(
        f"\nIngest complete: {stats['imported']} imported, "
        f"{stats['skipped_dup']} duplicates skipped, {stats['errors']} errors "
        f"(out of {stats['total']} .wav files)."
    )
    return 0 if stats["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
