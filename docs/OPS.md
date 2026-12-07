# 运维：这台机器上的 MedVLM 怎么起、怎么停、数据在哪

这份文档只讲“本机演示环境”，不是生产部署。生产部署见 `README.md` 的部署形态一节。

## 跑着什么

| 组件 | 端口 | 进程 | 数据目录 |
|---|---|---|---|
| Web 服务（FastAPI + SPA） | 8080 | `python -m medvlm serve --mock` | `data/`、`reports/` |
| MySQL 8.0.37（旁路实例） | 3307 | `mysqld.exe` | `mysql-data/` |

访问入口：<http://127.0.0.1:8080/app/>，登录页 `/app/#/login`。

演示账号：

- 患者 `patient / patient-demo`
- 医生 `doctor / doctor-demo`

## 手动起停

```powershell
# 起（先库后服务，两个脚本都是幂等的）
powershell -ExecutionPolicy Bypass -File scripts/start-mysql.ps1
powershell -ExecutionPolicy Bypass -File scripts/start-app.ps1

# 停
powershell -ExecutionPolicy Bypass -File scripts/stop-app.ps1
powershell -ExecutionPolicy Bypass -File scripts/stop-mysql.ps1
```

`start-app.ps1` 会自动先调 `start-mysql.ps1`，所以只跑它也可以。

## 开机自启

没有管理员权限，装不了 Windows 服务，所以用当前用户的启动目录：

```
%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\
├── medvlm-mysql.cmd   → scripts/start-mysql.ps1
└── medvlm-app.cmd     → scripts/start-app.ps1（内含先起库）
```

登录 Windows 后两个脚本会静默执行；端口已在监听时立即退出，不会重复启动。

想取消自启，删掉这两个 `.cmd` 即可。想改成系统服务（开机即起、不需要登录）需要管理员权限：

```powershell
# 以管理员身份运行
$bin = '"C:\Program Files\MySQL\MySQL Server 8.0\bin\mysqld.exe" --defaults-file="C:\Users\chenguanyu\Desktop\medical-vlm-main\my-medvlm.ini"'
# 末尾的 medvlm-mysql 不能省：mysqld 靠这个位置参数向 SCM 注册，
# 少了它进程会起来并监听端口，但 SCM 等不到握手，30 秒后报 1053。
sc.exe create medvlm-mysql binPath= "$bin medvlm-mysql" start= auto
sc.exe start medvlm-mysql

如果服务起不来（数据目录在用户目录下、SYSTEM 账号没有权限），改成本人账号运行：

sc.exe config medvlm-mysql obj= ".\chenguanyu" password= "你的Windows登录密码"
sc.exe start medvlm-mysql
```

## 为什么不用系统自带的 MySQL80（3306）

3306 上那套是系统安装的实例，root 密码未知（`1045 Access denied`），我们没有动它。为了不干扰它，旁路实例用 3307、独立数据目录、独立账号：

- 库：`medvlm`（utf8mb4）
- 账号：`medvlm / medvlm-demo-2026`
- 建表：`python scripts/init_mysql.py --dsn mysql://medvlm:medvlm-demo-2026@127.0.0.1:3307/medvlm`

拿到 3306 的 root 密码后，迁移只要三步：在 3306 建库和账号 → `init_mysql.py --dsn` 指向 3306 建表 → 把 `MEDVLM_STORAGE_MYSQL_DSN` 改成 3306 的地址。

## 数据与备份

- MySQL 数据文件：`mysql-data/`（已 gitignore）
- 病例原片：`data/workflow/patient_cases/<case_id>/image.png`
- 复核记录：`data/workflow/reviews/<review_id>/`
- 备份：`mysqldump -h 127.0.0.1 -P 3307 -u medvlm -p medvlm > backup.sql`

## 排错

- 服务 502 / 连不上：先 `curl http://127.0.0.1:8080/health`；返回 000 说明进程没起来，看 `.tmp/app-autostart.err.log`。
- 登录报 500：多半是 MySQL 没起，`mysqladmin -h 127.0.0.1 -P 3307 -u root ping`。
- 端口被旧进程占用（历史遗留会返回 `version 0.13.0`）：换端口启动，或按 PID 结束进程。
- 自启没生效：确认启动目录里两个 `.cmd` 还在，且 `scripts/` 路径没被移动。
