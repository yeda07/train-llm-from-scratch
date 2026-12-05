@echo off
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m streamlit run ui\chat_13m.py --server.port 8502 --client.showSidebarNavigation false
