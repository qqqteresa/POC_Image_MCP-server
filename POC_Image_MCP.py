from typing import List, Dict, Any, Optional, Tuple
from urllib.parse import urlparse, unquote
import os
import re
import glob
import stat
import shutil
import tempfile
import subprocess
import yt_dlp
from PIL import Image, ImageSequence
import imagehash
from mcp.server.fastmcp import FastMCP
import requests
from bs4 import BeautifulSoup
from git import Repo
import imageio_ffmpeg
import json

HAS_WHISPER = False
try:
    from faster_whisper import WhisperModel
    HAS_WHISPER = True
except Exception:
    HAS_WHISPER = False

mcp = FastMCP("POC_Image_MCP", log_level="DEBUG")

VIDEO_HINT_DOMAINS = [
    "youtube.com", "youtu.be", "vimeo.com", "bilibili.com"
]
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif")
# 影片副檔名（本地檔案用）
VIDEO_FILE_EXTS = (".mp4", ".webm", ".mov", ".mkv")
FFMPEG_BIN = None


def _head_content_type(url: str, timeout: int = 10) -> tuple[Optional[str], Optional[str]]:
    """
    回傳 (content_type, content_disposition)，網路失敗則回 (None, None)。
    """
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
        if not r.ok:
            return None, None
        ct = r.headers.get("Content-Type")
        cd = r.headers.get("Content-Disposition")
        return (ct.lower().strip() if ct else None, cd)
    except Exception:
        return None, None


def _looks_like_video_filename_from_cd(cd: Optional[str]) -> bool:
    """
    從 Content-Disposition 判斷檔名是否像影片（沒有副檔名也可能被省略）。
    """
    if not cd:
        return False
    # 常見格式: attachment; filename="xxx.mp4"
    m = re.search(
        r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd, flags=re.IGNORECASE)
    if not m:
        return False
    fn = unquote(m.group(1)).lower()
    return fn.endswith((".mp4", ".webm", ".mov", ".mkv"))


def ensure_ffmpeg() -> None:
    global FFMPEG_BIN
    env_ff = os.environ.get("FFMPEG_PATH")
    if env_ff and os.path.exists(env_ff):
        FFMPEG_BIN = env_ff
        return
    try:
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and os.path.exists(p):
            FFMPEG_BIN = p
            return
    except Exception:
        pass
    try:
        import shutil as _sh
        if _sh.which("ffmpeg"):
            FFMPEG_BIN = "ffmpeg"
            return
    except Exception:
        pass
    raise RuntimeError("找不到 ffmpeg，可設定 FFMPEG_PATH 或安裝 imageio-ffmpeg。")


def safe_filename(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name)


def is_image_path(path: str) -> bool:
    low = path.lower().split("?")[0]
    return low.endswith(IMG_EXTS)


def is_video_path(path: str) -> bool:
    low = path.lower().split("?")[0]
    return low.endswith(VIDEO_FILE_EXTS)


def is_probably_video_url(u: str) -> bool:
    u_l = (u or "").lower().split("?")[0]
    # 立即排除：圖片副檔名
    if any(u_l.endswith(ext) for ext in IMG_EXTS):
        return False
    # 立即判定：常見影片副檔名 / m3u8
    if any(u_l.endswith(ext) for ext in (".mp4", ".webm", ".mov", ".mkv", ".m3u8")):
        return True

    # 網域判斷
    try:
        netloc = (urlparse(u).netloc or "").lower()
        path = (urlparse(u).path or "").lower()
    except Exception:
        return False

    # 常見影片平台
    if any(d in netloc for d in VIDEO_HINT_DOMAINS):
        return True

    # NEW: GitHub user-attachments（很多影片沒有副檔名）
    if "github.com" in netloc and "/user-attachments/" in path:
        # HEAD 檢查 Content-Type
        ct, cd = _head_content_type(u, timeout=8)
        if ct:
            if ct.startswith("video/"):
                return True
            # 有些回 octet-stream，但檔名像影片
            if ct == "application/octet-stream" and _looks_like_video_filename_from_cd(cd):
                return True
        # HEAD 不可用時，保守地視為「可能是影片」，讓後續流程去試 ffmpeg
        return True

    return False


def ffmpeg_extract_all_frames(input_url_or_path: str, out_dir: str) -> List[str]:
    """
    以「每一幀」輸出 JPEG。注意：可能很大！
    之後仍會走你的 dedup + max_keep 篩選，不會全都回傳。
    """
    ensure_ffmpeg()
    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, "%06d.jpg")
    cmd = [
        FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-y",
        "-i", input_url_or_path,
        "-vsync", "0",          # 輸出所有原始幀
        "-frame_pts", "1",
        pattern,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, check=True)
    except subprocess.CalledProcessError:
        return []
    return sorted(glob.glob(os.path.join(out_dir, "*.jpg")))


def fetch_text(url: str, timeout: int = 20) -> Optional[str]:
    try:
        r = requests.get(url, timeout=timeout)
        if r.ok:
            return r.text
    except Exception:
        pass
    return None


def extract_links_from_github(repo_url: str) -> List[str]:
    urls: List[str] = []
    try:
        html = fetch_text(repo_url)
        if html:
            soup = BeautifulSoup(html, "html.parser")
            for a in soup.select("article a[href]"):
                href = a.get("href", "").strip()
                if not href:
                    continue
                if href.startswith("/"):
                    from urllib.parse import urlparse
                    p = urlparse(repo_url)
                    href = f"{p.scheme}://{p.netloc}{href}"
                urls.append(href)
        m = re.match(r"https?://github\.com/([^/]+)/([^/]+)", repo_url)
        if m:
            owner, repo = m.group(1), m.group(2).replace(".git", "")
            for branch in ["HEAD", "main", "master"]:
                raw = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/README.md"
                raw_text = fetch_text(raw)
                if raw_text:
                    found = re.findall(r'https?://[^\s)>\]"\'}]+', raw_text)
                    urls.extend(found)
                    break
    except Exception:
        pass
    out, seen = [], set()
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def robust_clone(repo_url: str, dst: str) -> str:
    clone_env = os.environ.copy()
    clone_env["GIT_PAGER"] = "cat"
    Repo.clone_from(repo_url, dst, env=clone_env)
    return dst


def on_rm_error(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def ytdlp_extract(url: str) -> Optional[dict]:
    ydl_opts = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "socket_timeout": 15,
        "extract_flat": "in_playlist",
        "noplaylist": False,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            return ydl.extract_info(url, download=False, process=False)
    except Exception:
        return None


def pick_best_direct_format(info: dict) -> Optional[str]:
    formats = info.get("formats") or []
    best_http_mp4, best_any = None, None
    for f in formats:
        u = f.get("url")
        if not u:
            continue
        if best_any is None:
            best_any = u
        if (f.get("vcodec") not in (None, "none")) and (f.get("acodec") not in (None, "none")):
            if "mp4" in (f.get("ext") or "") and u.startswith(("http://", "https://")):
                best_http_mp4 = u
    return best_http_mp4 or best_any


def resolve_playable_info(url: str) -> Optional[dict]:
    low = url.lower()

    # NEW: 直接處理 GitHub user-attachments，組成可播放資訊
    try:
        parsed = urlparse(url)
        if "github.com" in (parsed.netloc or "").lower() and "/user-attachments/" in (parsed.path or "").lower():
            # 再用 HEAD 確認一次（若能確認 video/* 更好）
            ct, cd = _head_content_type(url, timeout=8)
            if (ct and ct.startswith("video/")) or (ct == "application/octet-stream" and _looks_like_video_filename_from_cd(cd)) or (ct is None):
                # 填一個格式列表，讓 pick_best_direct_format 能直接回這個 URL
                return {
                    "id": os.path.basename(parsed.path) or "user_attachments_video",
                    "title": "github-user-attachments-video",
                    "webpage_url": url,
                    "formats": [{
                        "url": url,
                        "ext": "mp4",     # 沒副檔名也先標 mp4，後面我們用 ffmpeg 直接吃 URL
                        "vcodec": "h264",  # 給合理值，方便你的濾條件
                        "acodec": "aac"
                    }]
                }
    except Exception:
        pass

    if "twitter.com/" in low or "x.com/" in low:
        return None

    info = ytdlp_extract(url)
    if not info:
        return None
    if info.get("formats"):
        return info
    entries = info.get("entries") or []
    if entries:
        for e in entries:
            cand = e.get("webpage_url") or e.get("url") or ""
            if not cand and e.get("id") and ("youtube" in (info.get("extractor_key") or "").lower()):
                cand = f"https://www.youtube.com/watch?v={e['id']}"
            if not cand:
                continue
            sub = ytdlp_extract(cand)
            if sub and sub.get("formats"):
                return sub
    wp = info.get("webpage_url")
    if wp and wp != url:
        sub = ytdlp_extract(wp)
        if sub and sub.get("formats"):
            return sub
    return None


def ffmpeg_extract_frames_scene(input_url_or_path: str, out_dir: str) -> List[str]:
    ensure_ffmpeg()
    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, "%06d.jpg")
    cmd = [
        FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-y",
        "-i", input_url_or_path,
        "-vf", r"select=gt(scene\,0.4)",
        "-vsync", "vfr", "-frame_pts", "1",
        pattern,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, check=True)
    except subprocess.CalledProcessError as e:
        return []
    return sorted(glob.glob(os.path.join(out_dir, "*.jpg")))


def dedup_frames_by_phash(frames: List[str], distance: int = 6, max_keep: int = 16) -> List[str]:
    kept: List[str] = []
    last_hash = None
    for f in frames:
        try:
            h = imagehash.phash(Image.open(f))
        except Exception:
            continue
        if last_hash is None or (h - last_hash) > distance:
            kept.append(f)
            last_hash = h
        if len(kept) >= max_keep:
            break
    return kept


def collect_repo_images(repo_path: str, gif_max_frames: int = 8) -> List[str]:
    results: List[str] = []
    out_dir = os.path.join(repo_path, "_extracted_images_")
    os.makedirs(out_dir, exist_ok=True)
    for root, _, files in os.walk(repo_path):
        if ".git" in root or "_extracted_images_" in root:
            continue
        for fn in files:
            fp = os.path.join(root, fn)
            if not is_image_path(fp):
                continue
            try:
                ext = os.path.splitext(fn)[-1].lower()
                if ext == ".gif":
                    im = Image.open(fp)
                    frames = [frame.copy()
                              for frame in ImageSequence.Iterator(im)]
                    total = len(frames)
                    take = min(gif_max_frames, total)
                    indices = [round(i * (total - 1) / (take - 1))
                               for i in range(take)]
                    base = os.path.splitext(fn)[0]
                    for idx in indices:
                        fr = frames[idx].convert("RGB")
                        outp = os.path.join(out_dir, safe_filename(
                            f"{base}_frame{idx:03d}.jpg"))
                        fr.save(outp, format="JPEG", quality=95)
                        results.append(outp)
                else:
                    im = Image.open(fp).convert("RGB")
                    outp = os.path.join(out_dir, safe_filename(
                        fn if fn.lower().endswith((".jpg", ".jpeg")) else fn + ".jpg"))
                    im.save(outp, format="JPEG", quality=95)
                    results.append(outp)
            except Exception:
                continue
    return results


def collect_repo_videos(repo_path: str) -> List[str]:
    videos: List[str] = []
    for root, _, files in os.walk(repo_path):
        if ".git" in root or "_extracted_images_" in root or "video_frames" in root:
            continue
        for fn in files:
            fp = os.path.join(root, fn)
            if is_video_path(fp):
                videos.append(fp)
    return videos


def download_external_images(urls: List[str], dst_dir: str, gif_max_frames: int = 8) -> List[str]:
    from PIL import Image, ImageSequence
    import io as _io
    os.makedirs(dst_dir, exist_ok=True)
    out: List[str] = []
    for u in urls:
        try:
            r = requests.get(u, timeout=20)
            if not r.ok:
                continue
            is_gif = u.lower().split("?")[0].endswith(".gif")
            if is_gif:
                im = Image.open(_io.BytesIO(r.content))
                frames = [f.copy() for f in ImageSequence.Iterator(im)]
                total = len(frames)
                take = min(gif_max_frames, total)
                indices = [round(i * (total - 1) / (take - 1))
                           for i in range(take)]
                base = os.path.splitext(os.path.basename(
                    u.split("?")[0]) or "image")[0]
                for idx in indices:
                    fr = frames[idx].convert("RGB")
                    fn = safe_filename(f"{base}_frame{idx:03d}.jpg")
                    outp = os.path.join(dst_dir, fn)
                    fr.save(outp, format="JPEG", quality=95)
                    out.append(outp)
            else:
                im = Image.open(_io.BytesIO(r.content)).convert("RGB")
                base = os.path.basename(u.split("?")[0]) or "image.jpg"
                fn = safe_filename(base if base.lower().endswith(
                    (".jpg", ".jpeg")) else base + ".jpg")
                outp = os.path.join(dst_dir, fn)
                im.save(outp, format="JPEG", quality=95)
                out.append(outp)
        except Exception:
            continue
    return out


def safe_copy(src: str, dst_dir: str, prefer_name: Optional[str] = None) -> str:
    os.makedirs(dst_dir, exist_ok=True)
    base = prefer_name or os.path.basename(src)
    base = safe_filename(base)
    name, ext = os.path.splitext(base)
    out_path = os.path.join(dst_dir, base)
    idx = 1
    while os.path.exists(out_path):
        out_path = os.path.join(dst_dir, f"{name}_{idx:03d}{ext}")
        idx += 1
    shutil.copyfile(src, out_path)
    return out_path


def process_github_to_images_and_transcripts(
    github_url: str,
    max_frames_per_video: int = 16,
    enable_asr: bool = False,
    output_dir: Optional[str] = None
) -> Tuple[List[str], Dict[str, Any], List[Dict[str, Any]]]:
    """
    從 GitHub 倉庫擷取圖片/GIF frame/影片 frame，並輸出為本機 JPEG 路徑的 JSON。
    - Repo 內本地影片：以「每幀」抽圖，後續用 pHash 去重 + max_frames_per_video 截斷
    - 外部影片：
        * 直接 .mp4 連結 → 每幀抽圖
        * 平台影片（YouTube/BiliBili/Vimeo…）→ 使用 scene detect 抽關鍵幀
    - 外部/Repo 圖片與 GIF：轉為 JPEG（GIF 取等距多張）
    """
    github_url = github_url.split("?")[0]
    image_files: List[str] = []
    video_transcripts: List[Dict[str, Any]] = []
    stats = {
        "repo_images": 0,
        "external_images": 0,
        "videos": 0,
        "video_frames": 0,
        "skipped_videos": 0
    }

    # 臨時工作區
    tmpdir = tempfile.mkdtemp(prefix="gh_media_")
    repo_dir = os.path.join(tmpdir, "repo")

    # 先擷取 README 連結
    links = extract_links_from_github(github_url)
    video_links = [u for u in links if is_probably_video_url(u)]
    external_image_links = [u for u in links if is_image_path(u)]

    # Clone repo 並擷取 repo 內圖片/GIF
    try:
        robust_clone(github_url, repo_dir)
        gitdir = os.path.join(repo_dir, ".git")
        if os.path.exists(gitdir):
            shutil.rmtree(gitdir, onerror=on_rm_error)

        repo_imgs = collect_repo_images(repo_dir)  # 會把 GIF 轉成多張 JPEG
        stats["repo_images"] = len(repo_imgs)
        image_files.extend(repo_imgs)
    except Exception:
        pass

    # 下載 README 外部圖片與 GIF（轉多張）
    ext_img_dir = os.path.join(tmpdir, "ext_images")
    ext_imgs = download_external_images(external_image_links, ext_img_dir)
    stats["external_images"] = len(ext_imgs)
    image_files.extend(ext_imgs)

    # ===== 處理影片 =====
    # Repo 內本地影片（每幀抽圖）；外部影片依直連或平台選擇策略
    # 先蒐集 repo 內影片
    try:
        repo_videos = collect_repo_videos(repo_dir)
    except Exception:
        repo_videos = []

    if video_links or repo_videos:
        ensure_ffmpeg()

    frames_root = os.path.join(tmpdir, "video_frames")
    os.makedirs(frames_root, exist_ok=True)

    # 1) Repo 本地影片：每幀抽圖
    for vpath in repo_videos:
        try:
            vid_id = safe_filename(os.path.splitext(
                os.path.basename(vpath))[0] or "video")
            frames_dir = os.path.join(frames_root, f"local_{vid_id}")
            raw_frames = ffmpeg_extract_all_frames(vpath, frames_dir)
            if not raw_frames:
                stats["skipped_videos"] += 1
                continue

            kept_frames = dedup_frames_by_phash(
                raw_frames, distance=6, max_keep=max_frames_per_video)
            if not kept_frames:
                stats["skipped_videos"] += 1
                continue

            stats["videos"] += 1
            stats["video_frames"] += len(kept_frames)
            image_files.extend(kept_frames)
        except Exception:
            stats["skipped_videos"] += 1
            continue

    # 2) 外部影片：.mp4 直連→每幀；平台→scene detect
    for vurl in video_links:
        try:
            info = resolve_playable_info(vurl)
            if not info:
                stats["skipped_videos"] += 1
                continue

            direct = pick_best_direct_format(info) or info.get("url")
            if not direct:
                stats["skipped_videos"] += 1
                continue

            vid_id = safe_filename(
                info.get("id") or info.get("title") or "video")
            frames_dir = os.path.join(frames_root, f"ext_{vid_id}")

            # 判斷是否為 .mp4 直連
            if str(direct).lower().split("?")[0].endswith(".mp4"):
                raw_frames = ffmpeg_extract_all_frames(direct, frames_dir)
            else:
                raw_frames = ffmpeg_extract_frames_scene(direct, frames_dir)

            if not raw_frames:
                stats["skipped_videos"] += 1
                continue

            kept_frames = dedup_frames_by_phash(
                raw_frames, distance=6, max_keep=max_frames_per_video)
            if not kept_frames:
                stats["skipped_videos"] += 1
                continue

            stats["videos"] += 1
            stats["video_frames"] += len(kept_frames)
            image_files.extend(kept_frames)
        except Exception:
            stats["skipped_videos"] += 1
            continue

    # ===== 統一路徑輸出：寫入 output_dir，回傳 JSON 只含路徑，不含 base64 =====
    if output_dir is None:
        output_dir = os.path.abspath("./poc_images")
    consolidated = [safe_copy(p, output_dir) for p in image_files]

    images_json: List[Dict[str, Any]] = []
    for p in consolidated:
        try:
            size = os.path.getsize(p)
        except Exception:
            size = None
        images_json.append({
            "filename": os.path.basename(p),
            "path": p,                # 本機 JPEG 路徑
            "mime": "image/jpeg",
            "bytes": size
        })

    # 清理暫存（保留 output_dir 內的檔案）
    try:
        shutil.rmtree(tmpdir, onerror=on_rm_error)
    except Exception:
        pass

    return images_json, stats, video_transcripts


@mcp.tool()
def extract_visuals_from_github(
    github_url: str,
    max_frames_per_video: int = 16,
    enable_asr: bool = False,
    output_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    從指定的 GitHub 倉庫擷取多媒體資料並彙整輸出。

    功能：
    1. 擷取 README 與專案中的圖片、GIF（轉為多張 JPEG）、外部圖片連結
    2. 解析影片連結（YouTube、Vimeo、Bilibili 等）→ 抽取關鍵影格（去重後存成 JPEG）
    3. 將所有圖片彙整到當前路徑下的 `poc_images` 資料夾
    4. 回傳：
       - 所有圖片的實際檔案路徑
       - 影片逐字稿（可選，需啟用 ASR）
       - 圖片與影片的統計資訊123

    適用場景：
    - 讓 LLM 或其他工具鏈直接使用本地 JPEG 檔進行分析，而不需 Base64 編碼
    """
    try:
        # 不論誰呼叫（MCP/本地），若未指定就用 ./poc_images
        if output_dir is None:
            output_dir = os.path.abspath("./poc_images")

        image_files, stats, transcripts = process_github_to_images_and_transcripts(
            github_url=github_url,
            max_frames_per_video=max_frames_per_video,
            enable_asr=enable_asr,
            output_dir=output_dir
        )
        return {
            "image_files": image_files,
            "output_dir": output_dir,
            "stats": stats,
            "video_transcripts": transcripts
        }
    except Exception as e:
        import traceback
        return {"error": str(e), "traceback": traceback.format_exc()}


if __name__ == "__main__":
    print("Media MCP server running (stdio).")
    # MCP 啟動模式
    mcp.run(transport="stdio")

# if __name__ == "__main__":
#     # 本地測試
#     out_dir = os.path.abspath("./_llm_images")
#     res = extract_visuals_from_github(
#         'https://github.com/jaiguptanick/CVE-2019-0232',
#         max_frames_per_video=4,
#         enable_asr=False,
#         output_dir=out_dir
#     )

#     # 直接印出完整 JSON 內容
#     print(json.dumps({
#         "output_dir": res.get("output_dir"),
#         "stats": res.get("stats"),
#         "image_count": len(res.get("image_files", [])),
#         "image_files": res.get("image_files")  # ← 加上這行
#     }, ensure_ascii=False, indent=2))
