import sys
import json
import os
import requests
import time
from gtts import gTTS  # 구글 TTS 사용
from moviepy import AudioFileClip, ImageClip, concatenate_videoclips

# 윈도우 한글 인코딩 깨짐 방지
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# Pixabay API Key 설정 (본인의 키 입력)
PIXABAY_API_KEY = "58000181-56d7c060e1abab72e931c6837"
BASE_DIR = r"F:\Project\AI-course\n8n"

def create_shorts_from_scenes(
    assets_dir="output/assets", output_path="final_shorts.mp4"
):
    target_width = 1080
    target_height = 1920
    clip_list = []
    scene_index = 1

    while True:
        # 씬 파일 경로 정의 (예: output/assets/scene_1.jpg, output/assets/scene_1.mp3)
        img_path = os.path.join(assets_dir, f"scene_{scene_index}.jpg")
        aud_path = os.path.join(assets_dir, f"scene_{scene_index}.mp3")

        # 해당 씬의 파일들이 존재하지 않으면 루프 종료 (마지막 씬 도달)
        if not os.path.exists(img_path) or not os.path.exists(aud_path):
            break

        print(f"씬 {scene_index} 처리 중...")

        # 1. 오디오 로드 및 길이 측정
        audio_clip = AudioFileClip(aud_path)
        duration = audio_clip.duration

        # 2. 이미지를 오디오 길이만큼 보여주도록 설정
        image_clip = ImageClip(img_path)
        scale = max(
            target_width / image_clip.w,
            target_height / image_clip.h,
        )
        image_clip = (
            image_clip.resized(scale)
            .cropped(
                width=target_width,
                height=target_height,
                x_center=image_clip.w * scale / 2,
                y_center=image_clip.h * scale / 2,
            )
            .with_duration(duration)
        )

        # 3. 이미지와 오디오를 결합하여 하나의 서브 클립 생성
        video_clip = image_clip.with_audio(audio_clip)
        clip_list.append(video_clip)

        scene_index += 1

    if not clip_list:
        print("에러: 처리할 씬 파일이 없습니다.")
        return

    print(f"총 {len(clip_list)}개의 씬을 연결합니다...")

    # 4. 모든 씬 클립을 순서대로 이어 붙이기 (concatenate)
    final_video = concatenate_videoclips(clip_list)

    # 5. 최종 쇼츠 비디오 파일로 렌더링
    final_video.write_videofile(
        output_path,
        fps=24,
        codec="libx264",
        audio_codec="aac",
        preset="medium",
        bitrate="4000k",
    )

    print(f"최종 쇼츠 영상 생성 완료: {output_path}")


def download_comfy_image(query, output_path):
    """ComfyUI API를 이용해 쿼리 기반 이미지를 생성하고 output_path에 저장합니다."""

    # ComfyUI 로컬 서버 주소
    COMFY_URL = "http://127.0.0.1:8188"
    workflow_api_json_path = os.path.join(BASE_DIR, "workflow_api.json")
    # 1. 사전에 저장해둔 API 형식의 워크플로우 JSON 불러오기
    try:
        with open(workflow_api_json_path, "r", encoding="utf-8") as f:
            workflow = json.load(f)
    except FileNotFoundError:
        raise Exception(
            "workflow_api.json 파일이 없습니다. ComfyUI에서 'Save (API Format)'으로"
            " 추출 후 스크립트 경로에 넣어주세요."
        )

    # 2. 텍스트 프롬프트 노드를 찾아 사용자가 전달한 query(프롬프트)로 교체
    # (ComfyUI 워크플로우에서 CLIPTextEncode 노드의 "text" 입력을 동적으로 변경)
    prompt_updated = False
    for node_id, node_data in workflow.items():
        if (
            node_data.get("class_type") == "CLIPTextEncode"
            and "text" in node_data["inputs"]
        ):
            # 긍정 프롬프트(Positive Prompt) 영역에 query 주입
            node_data["inputs"]["text"] = query
            prompt_updated = True
            break

    if not prompt_updated:
        raise Exception(
            "워크플로우에서 CLIPTextEncode 노드를 찾지 못했습니다. API JSON"
            " 설정을 확인해주세요."
        )

    # 3. ComfyUI 서버에 이미지 생성 작업 큐(Queue) 등록 요청
    payload = {"prompt": workflow}
    response = requests.post(f"{COMFY_URL}/prompt", json=payload)
    resp_data = response.json()
    prompt_id = resp_data.get("prompt_id")

    if not prompt_id:
        raise Exception(f"ComfyUI 작업 등록 실패: {resp_data}")

    print(
        f"🎨 [ComfyUI] 이미지 생성 작업 전송됨 (Prompt ID: {prompt_id}). 생성"
        " 대기 중..."
    )

    # 4. 작업이 완료될 때까지 상태 확인 (Polling Loop)
    image_filename = None
    subfolder = ""
    folder_type = "output"

    while True:
        history_res = requests.get(f"{COMFY_URL}/history/{prompt_id}")
        history_data = history_res.json()

        if prompt_id in history_data:
            # 작업 완료 시점의 출력 결과물 정보 추출
            outputs = history_data[prompt_id]["outputs"]
            for node_output in outputs.values():
                if "images" in node_output:
                    image_info = node_output["images"][0]
                    image_filename = image_info["filename"]
                    subfolder = image_info["subfolder"]
                    folder_type = image_info["type"]
                    break
            break
        time.sleep(1)  # 1초마다 완료 여부 체크

    if not image_filename:
        raise Exception("이미지 생성 결과 파일을 찾지 못했습니다.")

    # 5. 생성된 이미지 파일 다운로드 및 지정된 경로에 저장
    image_url_params = {
        "filename": image_filename,
        "subfolder": subfolder,
        "type": folder_type,
    }
    img_res = requests.get(f"{COMFY_URL}/view", params=image_url_params)

    with open(output_path, "wb") as f:
        f.write(img_res.content)

    print(f"✨ 이미지 다운로드 및 저장 완료: {output_path}")


def download_pixabay_image(query, output_path):
    """Pixabay API를 이용해 안전한 키워드로 이미지를 검색하고 다운로드"""
    # 씬 번호나 순서에 따라 무난한 배경 키워드 매칭
    fallback_keywords = [
        "aesthetic background",
        "dark mood background",
        "cinematic landscape",
        "abstract texture",
    ]
    search_query = "aesthetic background"  # 기본값

    # query가 너무 길거나 복잡하면 Pixabay가 에러를 내므로 단순 키워드 추출 시도
    if query:
        # 영어 포함 여부 확인 간단 체크 후, 너무 길면 기본 키워드로 대체
        if len(query) < 30 and all(ord(c) < 128 for c in query):
            search_query = query

    url = f"https://pixabay.com/api/?key={PIXABAY_API_KEY}&q={requests.utils.quote(search_query)}&image_type=photo&orientation=vertical&safesearch=true&per_page=3"

    try:
        response = requests.get(url)
        data = response.json()

        if data.get("hits") and len(data["hits"]) > 0:
            image_url = data["hits"][0]["largeImageURL"]
            img_data = requests.get(image_url).content
            with open(output_path, "wb") as f:
                f.write(img_data)
            print(f"이미지 다운로드 성공: {output_path} (검색어: {search_query})")
        else:
            # 검색 결과가 없으면 첫 번째 폴백 키워드로 재시도
            fallback_url = f"https://pixabay.com/api/?key={PIXABAY_API_KEY}&q=background&image_type=photo&orientation=vertical&safesearch=true&per_page=3"
            res2 = requests.get(fallback_url)
            data2 = res2.json()
            if data2.get("hits"):
                img_data = requests.get(data2["hits"][0]["largeImageURL"]).content
                with open(output_path, "wb") as f:
                    f.write(img_data)
                print(f"이미지 다운로드 성공 (대체 검색): {output_path}")
            else:
                print(f"경고: 이미지를 찾지 못했습니다.")
    except Exception as e:
        print(f"에러: 이미지 다운로드 중 오류 발생 ({e})")


def main():
    # 입력 파일 경로 설정
    input_json_path = os.path.join(BASE_DIR, "output", "input_data.json")

    if not os.path.exists(input_json_path):
        print(f"에러: 입력 JSON 파일을 찾을 수 없습니다: {input_json_path}")
        sys.exit(1)

    try:
        with open(input_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"에러: JSON 파일을 파싱하는 중 오류가 발생했습니다: {e}")
        sys.exit(1)

    title = data.get("title", "쇼츠_영상")
    scenes = data.get("scenes", [])

    print(f"=== [쇼츠 자동화 & 에셋 다운로드 시작] ===")
    print(f"제목: {title}")
    print(f"총 씬 수: {len(scenes)}개\n")

    output_dir = os.path.join(BASE_DIR, "output", "assets")
    os.makedirs(output_dir, exist_ok=True)

    for i, scene in enumerate(scenes):
        scene_num = scene.get("scene_number", i + 1)
        narration = scene.get("narration", "")
        image_prompt = scene.get("image_prompt", "")

        print(f"--- [Scene {scene_num} 처리 중] ---")

        # 1. gTTS 오디오 생성 (.mp3)
        audio_path = os.path.join(output_dir, f"scene_{scene_num}.mp3")
        print(f"음성 생성 중: {narration[:20]}...")
        tts = gTTS(text=narration, lang="ko", slow=False)
        tts.save(audio_path)
        print(f"오디오 저장 완료: {audio_path}")

        # 2. comfy 이미지 다운로드 (.jpg)
        image_path = os.path.join(output_dir, f"scene_{scene_num}.jpg")
        search_keyword = image_prompt if image_prompt else "aesthetic background"
        download_comfy_image(search_keyword, image_path)
        print("-" * 30)

    # 최종 합성용 데이터 경로 저장
    current_shorts_path = os.path.join(
        BASE_DIR, "output", "current_shorts.json"
    )
    with open(current_shorts_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("\n성공: 모든 에셋 준비 및 JSON 저장이 완료되었습니다.")
    create_shorts_from_scenes(output_dir, "final_shorts.mp4")


if __name__ == "__main__":
    main()
