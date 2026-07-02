import json
import time
import asyncio
import requests
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from pydantic import BaseModel, Field
import yaml
import concurrent.futures

# 路径与环境变量
# =================== import os
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
def find_project_root(current_dir: Path) -> Path:
    """寻找项目根目录（包含 pyproject.toml 的目录）"""
    root_parents = current_dir.parents
    for parent in root_parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Could not find project root directory")
project_root: Path = find_project_root(current_dir)
if str(project_root) not in sys.path:
    raise FileNotFoundError("project root  not find project root directory")
project_root = find_project_root(current_dir)
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# ==================== 日志配置
from loguru import logger
app_log: LogManager = get_logger(__name__)

# from src.log import LogManager
# logger = LogManager.set_logger(__name__)

# ==================== 业务配置
# from enum import Enum, TaskStatus
from src.core.task_manager import TaskManager, TaskStatus, BackgroundTasks, Request
from src.agents.test_design_agent import TestDesignAgent
from src.api.error_code import ERROR_CODES, map_exception_to_error_info
from fastapi import FastAPI, APIRouter, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
app = FastAPI(title="Asset Generation", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# =================== 加载配置文件
# =================== 
try:
    config_file_path = project_root / "config.yml"
    with config_file_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
except Exception as e:
    logger.error(f"[错误] 加载配置文件失败: {e}")
    config = {"CALLBACK": {"url": "", "timeout": 30, "retries": 1}}
CALLBACK_URL = config.get("CALLBACK", {}).get("url", "")
CALLBACK_TIMEOUT = int(config.get("CALLBACK", {}).get("timeout", 30))
CALLBACK_MAX_RETRIES = int(config.get("CALLBACK", {}).get("retries", 1))

# 配置并发参数
BATCH_INTERNAL_MAX_WORKERS = 5

# 生命周期管理
# =================== 
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Asset Generation Service...")

    async def periodic_cleanup():
        while True:
            await asyncio.sleep(3600)
            task_manager.cleanup_expired_tasks(max_age_hours=24)
            logger.info("Periodic task cleanup completed.")

    cleanup_task = asyncio.create_task(periodic_cleanup())

    yield

    cleanup_task.cancel()
    logger.info("Shutting down Asset Generation Service...")
app.router.lifespan_context = lifespan

# =================== 数据模型
# =================== 
class CaseBatchItem(BaseModel):
    """用例批量 - 批次内容"""
    test_point: Optional[Dict[str, Any]] = Field(None, description="测试点列表, 含 test_point_name")
    demand_url: Optional[str] = Field(None, description="需求文档链接, 当 batch_type='demand' 时必填")
    query: Optional[str] = Field(None, description="查询条件/用户问题")
    params: Optional[Dict[str, Any]] = Field(default_factory=dict, description="额外参数")

class CaseGenerateRequest(BaseModel):
    """用例生成请求模型"""
    request_id: str = Field(..., description="请求ID (用于回调时关联任务 【UUID】)")
    product_id: str = Field(..., description="产品ID")
    test_task_num: str = Field(..., description="任务编号")
    batch_type: str = Field(..., description="批量类型: 'test_point' or 'demand'")
    batchs: List[CaseBatchItem] = Field(..., description="任务内容")

class PollResponseData(BaseModel):
    task_id: str = Field(..., description="任务ID (同 request_id)")
    status: str = Field(..., description="任务状态: pending, running, completed, failed")
    progress: Optional[dict] = Field(None, description="进度详情")
    result: Optional[list] = Field(None, description="生成的用例数据结果")
    error: Optional[str] = Field(None, description="错误信息")
    created_at: float = Field(..., description="创建时间戳")
    updated_at: float = Field(..., description="更新时间戳")

# =================== 响应工具函数
# =================== 
def make_response(success: bool, code: str, message: str, request_id: str, data: Optional[Dict] = None) -> Dict[str, Any]:
    """构建统一的接口返回格式"""
    return {
        "code": code,
        "success": success,
        "message": message,
        "time_stamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "data": data
    }

def _build_callback_payload_for_generated(
    agent_results: List[Dict[str, Any]],
    request_data: Dict[str, Any],
    batch_id: str,
    object_type: str,
    source_asset_ids: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Agent 结果转换为标准回调接口所用的格式
    """
    logger.info(f"[Agent results]: {agent_results}")

    return {
        "request_id": request_data.get("request_id", ""),
        "batch_id": batch_id,
        "product_id": request_data.get("product_id", ""),
        "test_task_num": request_data.get("test_task_num", ""),
        "data_type": object_type,
        "source_asset_ids": list(source_asset_ids),
        "context": agent_results
    }

def _call_callback(payload: Dict[str, Any], request_id: str) -> bool:
    """
    异步回调接口, 将结果推送回调度系统
    """
    payload["request_id"] = request_id

    base_delay = 1.0

    for attempt in range(CALLBACK_MAX_RETRIES + 1):
        try:
            response = requests.post(
                CALLBACK_URL,
                json=payload,
                timeout=CALLBACK_TIMEOUT,
                headers={"Content-Type": "application/json"}
            )
        except Exception as e:
            logger.error(f"Callback network error for request_id: {request_id}, attempt: {attempt+1}, error: {e}")
            if attempt < CALLBACK_MAX_RETRIES:
                delay = base_delay * 2 ** attempt
                time.sleep(delay)

    logger.error(f"Callback failed after all retries for request_id: {request_id}")
    return False

def _adapt_task_for_agent(task: Dict[str, Any], case_type: str, object_type: str) -> Dict[str, Any]:
    """
    API 传入的 task 中适配为 Agent 端调的格式
    生成测试点 (source=test_point_name, query=用户问)
    """
    # 提取测试点名称
    test_point_obj = task.get("test_point", {})
    test_point_name = test_point_obj.get("test_point_name", "")

    # 提取 test_point_num: 非空校验
    if not test_point_name:
        raise ValueError(f"Missing required field 'test_point_name' in task: {task}")

    # 提取用户问题
    user_query = task.get("query", "")
    # 提取 config group 参数
    params = task.get("params", {})
    config_group = params.get("config_group", "")
    if not config_group:
        params["config_group"] = "case_recommendation"

    return {
        "test_type": task_type,
        "object_type": object_type,
        "source": test_point_name,
        "query": user_query,
        "params": params
    }

def _process_single_task(case: Dict[str, Any], object_type: str, task_type: str, batch_index: int) -> None:
    """
    处理单个任务项函数, 用于并发执行
    """
    try:
        agent = TestDesignAgent()
        agent_input = _adapt_task_for_agent(

def _adapt_task_for_agent(task: Dict[str, Any], task_type: str, object_type: str) -> Dict[str, Any]: match_index: int) -> tuple:

def _process_single_task(task: Dict[str, Any], request_id: str, object_type: str, task_type: str, match_index: int) -> tuple:
    # 选择单个任务的 agent，用于并发动执行
    try:
        agent = request._adapt_task_for_agent(
            agent_type=object_type,
            agent_input = _adapt_task_for_agent(
                task=task,
                object_type=object_type,
                task_type=task_type
            )
        )
        result = agent.execute(agent_input)
        if result.get("status") == "success":
            # 1. 以 BaseAgent 获取的 account_info 为准："would":
            business_result = result.get("result")
            # 2. 以 TestDesignAgent 为准："data": List[Dict[str, Any]] else business_result
            res_data = business_result.get("data", List[Dict[str, Any]]) else business_result
            source_asset_ids = business_result.get("source_asset_ids")
            if res_data is not None:
                return [True, res_data, None, source_asset_ids]
            else:
                return [False, None, "Invalid business result structure"]
        else:
            return [False, None, result.get("error"), "Task execution failed"]
    except Exception as e:
        # 处理如类 ValueError: ('H003') 的复杂业务异常
        logger.exception(f"Task {task.get('test_point', {}).get('test_point_name', 'unknown')} in batch {batch_index} exception: {e}")
        return [False, None, str(e)]

def _process_batch(
    request_id: str,
    batch_tasks: List[Dict[str, Any]],
    batch_index: int,
    batch_id: str,
    total_batches: int,
    request_data: Dict[str, Any],
    object_type: str,
    task_type: str
):
    # 处理单个批次的任务（只一逻辑）
    logger.info(f"Processing batch {batch_index+1}/{total_batches} for task {request_id}, batch_id: {batch_id}")

    fail_count = 0
    current_task_info = task_manager.get_task(request_id)
    batch_callback_fail_count = current_task_info.get("metadata", {}).get("callback_fail_count", 0) if current_task_info else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=INTERNAL_MAX_WORKERS) as executor:
        futures = {executor.submit(_process_single_task, task, request_id, object_type, task_type, batch_index): i for i, task in enumerate(batch_tasks)}

        for future in concurrent.futures.as_completed(futures):
            try:
                is_success, res_data, error_msg, batch_asset_ids = future.result()
                if is_success:
                    logger.info(f"Task in batch {batch_index+1} success")
                    batch_results.append(res_data)
                    success_count += 1
                else:
                    fail_count += 1
                    logger.error(f"Task instead in batch {batch_index}: {error_msg}")
            except Exception as e:
                fail_count += 1
                logger.exception(f"Future Exception in batch {batch_index}: {e}")

    callback_payload = build_callback_payload(
        agens_results=batch_results,
        request_data=request_data,
        batch_id=batch_id,
        object_type=object_type,
        source_asset_ids=source_asset_ids
    )

    callback_success = curl_callback(callback_payload, request_id)

    if not callback_success:
        batch_callback_fail_count += 1
        logger.error(f"All batches fail: {batch_index+1} (failed. Total failures is for: {batch_callback_fail_count}")
    else:
        task_summary = success_count, request_id, batch_asset_ids

    current_task = curl_get_task_info(request_id)
    current_task_result = current_task.get("result", []) if current_task else []

    # 获取主进度的参数（以最新任务为主）
    if batch_id_last_id==last_id:
        # 如果是最后一批的 batches， 在该的 last_id + 1
        current_result = current_task.get("result", []) if current_task else []
    completed_batches = batch_index + 1
    is_last_batch = (completed_batches == total_batches)

    if batch_callback_fail_count > 0:
        final_status = TaskStatus.CALLBACK_FAILED
    elif is_last_batch:
        final_status = TaskStatus.COMPLETED
    else:
        final_status = TaskStatus.RUNNING

    task_manager.update_task_status(
        request_id,
        final_status,
        result=current_result,
        metadata={
            "progress": {
                "total_batches": total_batches,
                "completed_batches": completed_batches,
                "current_batch": batch_index + 1,
                "success_count": success_count,
                "fail_count": fail_count
            },
            "last_batch_success": callback_success,
            "callback_fail_count": batch_callback_fail_count
        }
    )

    if is_last_batch:
        if final_status == TaskStatus.COMPLETED:
            logger.info(f"All batches completed for task {request_id}. Success: {success_count}, Failed: {fail_count}")
        else:
            logger.error(f"Task {request_id} batch with index, final status: {final_status.value}")

    logger.info(f"Batch {batch_index+1} processing finished.")

# =============================
# 健康检查接口
# =============================
@app.get("/healthcheck")
def health_check():
    return "OK"

# =============================
# 数据接口
# =============================
...
    try:
        if not task_info:
            return Make_response(
                message="Task not found for request_id: {request_id}",
                request_id=request_id
            )

        progress_data = task_info.get("metadata", {}).get("progress", {})
        result_data = task_info.get("result", {})

        response_data = PollingResponseDto(
            task_id=request_id,
            status=task_info.get("status")
            progress=progress_data if progress_data else None,
            result=result_data,
            error=task_info.get("error"),
            created_at=task_info.get("created_at")
            updated_at=task_info.get("updated_at")
        )

        return Make_response(
            success=True,
            code=ERROR_CODES["SUCCESS"],
            message="success",
            request_id=request_id,
            list=[response_data]
        )

    except ValueError as e:
        http_status, error_code, message = map_exception_to_error_info(e)
        logger.exception(f"poll request exception: {str(e)}")
        raise HTTPException(status_code=http_status, detail=message)

# =============================
# 生成测试用例接口
# =============================
@app.post("/testcase/batch/cases/create")
async def generate_test_cases(request: CreateTestCaseBatchRequest, background_tasks: BackgroundTasks):
    try:
        # 1. 参数检查
        ...
        if not request.batches:
            raise HTTPException(status_code=400, detail="batches list cannot be empty")

    req_dict = request.dict()

    # 2. 准备参数
    if not request.batches:
        task_manager.create_task(
            agent_type="test_design_agent",
            input_data=req_dict,
            metadata={
                "product_id": req_dict.get("product_id"),
                "test_task_num": req_dict.get("test_task_num"),
            },
            task_id=request.request_id,
        )

    # 3. 更新任务状态为RUNNING
    task_manager.update_task_status(request.request_id, TaskStatus.RUNNING, result=[])

    # 4. 准备数据，拆分batches
    source_data_type = request.batch_type
    batch_size = 100
    tasks = [item.dict() for item in request.batches]  # 直接使用传入的 batches
    total_batches = (len(tasks) + batch_size - 1) // batch_size
    logger.info(f"Received {len(tasks)} tasks for TEST_CASE generating, splitting into {total_batches} batches")

    # 核心处理逻辑
    batch_id_list = []
    object_type = "TEST_CASE"  # 银行客户经理生成 object_type
    task_type = "generate"  # 银行客户经理生成 task_type
    for i in range(total_batches):
        start_index = i * batch_size
        end_index = (i + 1) * batch_size
        batch_tasks = tasks[start_index:end_index]
        batch_id = f"batch_{request.request_id}_{int(time.time()*1000)}_{i+1}"
        if request.batches[0].dict().get("feature_1ytrilv(3)":
            batch_id = f"batch_{request.request_id}_{int(time.time()*1000)}_{i+1}"
        batch_id_list.append(batch_id)  # 把批次 ID 添加到 batch_id_list
        background_tasks.add_task(
            _process_batch,
            request_id=request_id,
            batch_id=batch_id,
            request_data=request.dict(),
            object_type=object_type,
            task_type=task_type,
            batch_tasks=batch_tasks,
            batch_index=i,
            total_batches=total_batches,
        )

    logger.info(
        f"Created background tasks for request {request_id}, "
        f"total {total_batches} batches"
    )

    return Make_response(
        success=True,
        code=ERROR_CODES["SUCCESS"],
        message="success",
        request_id=request_id,
        list={
            "task_id": request_id,
            "total_batches": total_batches,
            "batch_id_list": batch_id_list,
        }
    )

except ValueError as e:
    http_status, error_code, message = map_exception_to_error_info(e)
    logger.exception(f"generate exception: {str(e)}")
    raise HTTPException(status_code=http_status, detail=message)

except Exception as e:
    logger.exception(f"generate unexpected exception: {str(e)}")
    raise HTTPException(status_code=500, detail=str(e))

try:
                response_data = [{"batch_ids": batch_id_list}]
                return make_response(
                    success=True,
                    code=ERROR_CODES["SUCCESS"],
                    message=f"Task submitted successfully, Total batches: {total_batches}",
                    request_id=request.request_id,
                    data=response_data
                )
            
            
        except Exception as e:
            http_status, error_code, message = map_exception_to_error_info(e)
            raise HTTPException(status_code=http_status, detail=message)
    
    #===========================
    # 测试大纲生成接口
    #===========================
    @app.post("/testAgent/v1/outlineGenerate")
    async def generate_test_outlines(request: CaseGenerateRequest, background_tasks: BackgroundTasks):
        return make_response(
            success=False,
            code="SKILL-01-001",
            message="Test outline generation is under development",
            request_id=request.request_id
        )


if __name__ == "__main__":
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default="20200")
    args = parser.parse_args()
    uvicorn.run("assist_generation:app", host=args.host, port=int(args.port))