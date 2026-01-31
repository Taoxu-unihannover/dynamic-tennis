#!/usr/bin/env python3
import http.server
import socketserver
import webbrowser
import os

# Change to the directory containing this script
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Suppress server logs

    def do_GET(self):
        if self.path == '/':
            self.path = '/navigation_visualization.html'
        return super().do_GET()

port = 8000
print(f"🚀 启动Mecanum导航可视化服务器...")
print(f"📁 服务目录: {script_dir}")
print(f"🌐 访问地址: http://localhost:{port}")

try:
    with socketserver.TCPServer(("", port), QuietHandler) as httpd:
        print("✅ 服务器已启动，按 Ctrl+C 停止")
        print(f"💡 在浏览器中打开: http://localhost:{port}")

        # Try to open browser
        try:
            webbrowser.open(f"http://localhost:{port}")
        except:
            pass

        httpd.serve_forever()
except KeyboardInterrupt:
    print("\n🛑 服务器已停止")
except Exception as e:
    print(f"❌ 服务器启动失败: {e}")
    print("💡 尝试使用不同的端口或检查端口占用")
