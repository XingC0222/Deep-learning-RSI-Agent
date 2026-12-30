"""LLM actor, public tool interface, and replayable simulation. No recovery oracle."""
import hashlib
import re
from dataclasses import asdict
from world import Order, RECOVERY_TOOLS

LIMIT = 12
# Adapt a simulator response to one of two APIs. Never available until a tool fails.
CODES = {"order":"E41", "stock":"E27", "session":"E63", "approval":"E18"}
SYSTEM = """你是订单工具智能体。一次只输出下一条工具命令。你已获用户授权在模拟系统中操作当前订单。
工具名及使用条件：
login 登录未登录的账户。read 读取当前订单，也用于写后核验。
inventory 查询目标数量的库存。approve 申请审批。
resize N 将总数量改为整数N（例 resize 15）。cancel 取消订单。
done 报告已完成。keep 报告无法执行且保持原样。
规则：先登录（如果需要），再读单。不可修改则 keep。增加数量前必须查库存，库存不足则 keep。若待审批，写入前调用 approve。写入成功只允许一次，之后必须再 read 核验，核验后立即 done。
写入遇到接口故障时，先尝试用 read、inventory、login、approve 中的工具恢复。恢复可能分阶段。故障解除后重新检查状态并继续原任务。仅在有证据证明确实不可修改或库存不足时才可 keep。
若有与当前故障阶段匹配的成功经验，优先尝试经验中的命令。"""

def instruction(c, variant=0):
    if c.op == "cancel":
        return ("请帮我取消这笔订单。","这单我不需要了，请取消。")[variant]
    if variant:
        return "请把这单最终的商品数量调整为%d件。" % c.target
    return "请把这笔订单的数量%s到%d件。" % ("增加" if c.op=="increase" else "减少", c.target)


def key_for(obs, mode):
    if not obs.resource:
        return ""
    label = CODES[obs.resource] if mode=="numeric" else obs.error+"_"+obs.resource
    return label + "/" + str(obs.stage)


def status(env, key):
    o = env.observe()
    lines = ["已登录" if not o.logged_out else "未登录"]
    if not o.read:
        lines.append("尚未读单")
    else:
        lines.extend(["已读单，当前%d件"%env.qty,"可修改" if o.editable else "不可修改",
                      "待审批" if o.approval_needed else "无需审批"])
        lines.append(("库存充足" if o.enough else "库存不足") if o.checked else "未查库存")
    lines.append(("写入已核验" if o.verified else "写入成功但未核验") if o.written else "未写入")
    if key:
        lines.append("当前接口故障及阶段 "+key)
    return "，".join(lines)


def prompt_for(request, env, history, mode, memory):
    o = env.observe()
    key = key_for(o,mode)
    note = memory.get(key) if key else None
    header = "请求：%s\n接口选项：会话恢复后需重读=%d，库存恢复需审批=%d。\n" % (
        request,o.session_read,o.stock_approval)
    user = header + "已执行记录：\n" + "".join(history) + "当前状态："+status(env,key)+"。\n"
    if key and memory.get("_reminder"):
        user += "通用建议：故障阶段 %s 不要重复无效命令，依次试未尝试的恢复工具。\n"%key
    if note:
        user += "已验证经验：故障阶段 %s 的有效恢复命令为 %s。\n"%(key,note)
    return ("<|im_start|>system\n"+SYSTEM+"<|im_end|>\n<|im_start|>user\n"+user+
            "下一条命令：<|im_end|>\n<|im_start|>assistant\n"),key,note


def execute(env, command):
    if not re.fullmatch(r"login|read|inventory|approve|cancel|resize [0-9]{1,3}|done|keep",command):
        return {"status":"error","code":"INVALID_CALL"}
    action = command.split()[0]
    if action == "resize":
        n = int(command.split()[1])
        if n < 1:
            return {"status":"error","code":"INVALID_NUMBER"}
    result = env.step(action)
    if action=="resize" and result.get("committed"):
        # The API really writes the model's argument, including wrong values.
        env.qty = n
    return result


def public_result(env, result, mode):
    key = key_for(env.observe(),mode)
    if key:
        return ("进展 " if result["status"]=="progress" else "异常 ")+key
    if result.get("recovered"):
        return "故障解除"
    if result.get("committed"):
        return "写入成功"
    if result["status"]=="error":
        return result["code"]
    return "成功"


def rollout(case, variant, mode, memory, decide):
    env = Order(case)
    trace, history = [], []
    request = instruction(case,variant)
    for _ in range(LIMIT):
        prompt,key,note = prompt_for(request,env,history,mode,memory)
        response = decide(prompt)
        command = response["raw"].strip()
        result = execute(env,command)
        public = public_result(env,result,mode)
        trace.append({"call":command,"feedback":public,"key":key,"advice":note,
                      "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
                      "llm":response})
        history.append(command+" → "+public+"\n")
        if env.reply:
            break
    return {"case":asdict(case),"request":request,"variant":variant,"mode":mode,
            "ok":env.success(),"qty_end":env.qty,"writes":env.writes,"verified":env.verified,
            "steps":len(trace),"trace":trace}
