# vidtest - Django Application

A production-ready Django project template using Docker, PostgreSQL, Redis, and Celery.

## Project Structure

```
.
├── app/                          # Django application
│   ├── core/                     # Django project settings
│   │   ├── config/               # Configuration files
│   │   │   ├── base.py          # Base settings
│   │   │   └── dev_settings.py  # Development settings
│   │   ├── static/              # Static files
│   │   │   ├── css/
│   │   │   ├── images/
│   │   │   └── js/
│   │   ├── asgi.py
│   │   ├── celery.py            # Celery configuration
│   │   ├── settings.py          # Settings entry point
│   │   ├── urls.py
│   │   └── wsgi.py
│   ├── app/                      # Main application
│   │   ├── management/
│   │   │   └── commands/        # Custom management commands
│   │   ├── migrations/
│   │   ├── admin.py
│   │   ├── apps.py
│   │   ├── models.py
│   │   ├── tests.py
│   │   ├── urls.py
│   │   └── views.py
│   ├── users/                    # Users application
│   │   ├── migrations/
│   │   ├── admin.py
│   │   ├── apps.py
│   │   ├── forms.py
│   │   ├── models.py            # Custom AppUser model
│   │   ├── tests.py
│   │   ├── urls.py
│   │   └── views.py
│   ├── requirements.txt          # Production dependencies
│   ├── requirements.dev.txt      # Development dependencies
│   └── manage.py
├── compose/                      # Docker configuration
│   ├── Dockerfile               # Multi-stage Dockerfile
│   └── start.sh                 # Container startup script
├── env_files/                    # Environment files
│   └── .env.example             # Example environment variables
├── docker-compose.yaml          # Docker Compose configuration
└── .gitignore
```

## Features

- **Django 5.2.4** - Latest Django version
- **Custom User Model** - Email-based authentication with AppUser
- **Docker** - Multi-stage builds for optimized images
- **PostgreSQL 16** - Production-ready database
- **Redis 7** - Caching and message broker
- **Celery** - Distributed task queue
- **WhiteNoise** - Static file serving
- **CORS Headers** - API-ready with CORS support
- **Health Checks** - Database and Redis health monitoring
- **Optional GPU Support** - CUDA/NVIDIA GPU support for ML/AI workloads

## GPU Support (Optional)

This template includes optional NVIDIA GPU/CUDA support for machine learning and AI workloads.

### Prerequisites for GPU

- NVIDIA GPU with CUDA support
- NVIDIA drivers installed on host
- nvidia-container-toolkit

### Enabling GPU Support

#### Step 1: Install nvidia-container-toolkit

**For Pop!_OS users:** First set up package pinning to avoid conflicts:
```bash
# Create package priority file
sudo tee /etc/apt/preferences.d/nvidia-docker-pin-1002 > /dev/null <<EOF
Package: *
Pin: origin nvidia.github.io
Pin-Priority: 1002
EOF
```

**For all distributions:**
```bash
# Add NVIDIA repository
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

#### Step 2: Fix Pop!_OS-specific issues (if applicable)

If you're on Pop!_OS and encounter "Failed to initialize NVML: Unknown Error":
```bash
# Edit runtime config
sudo nano /etc/nvidia-container-runtime/config.toml

# Change this line:
# no-cgroups = true
# To:
# no-cgroups = false

# Save and restart Docker
sudo systemctl restart docker
```

#### Step 3: Enable GPU in docker-compose.yaml

Edit `docker-compose.yaml` and uncomment the GPU configuration sections:
   ```yaml
   web:
     build:
       context: .
       dockerfile: ./compose/Dockerfile
       args:
         USE_GPU: "true"  # Uncomment this
     # ... other config ...
     deploy:
       resources:
         reservations:
           devices:
             - driver: nvidia
               count: all
               capabilities: [gpu]  # Uncomment this section
   ```

#### Step 4: Rebuild and verify

```bash
# Rebuild with GPU support
docker compose up --build

# Verify GPU access
docker compose exec web nvidia-smi
```

### GPU Dependencies

When GPU is enabled, the Docker image uses:
- NVIDIA CUDA 12.3.1 base images
- cuDNN 9 for deep learning
- Ubuntu 22.04 (instead of Alpine)

To use GPU-accelerated libraries (PyTorch, TensorFlow, etc.), add them to `app/requirements.txt`:

```txt
# For PyTorch with CUDA
torch==2.1.0+cu121
torchvision==0.16.0+cu121
--extra-index-url https://download.pytorch.org/whl/cu121

# For TensorFlow with CUDA
tensorflow[and-cuda]==2.15.0
```

### Troubleshooting GPU

If you encounter "Failed to initialize NVML: Unknown Error":
1. Check `/etc/nvidia-container-runtime/config.toml`
2. Ensure `no-cgroups = false`
3. Restart Docker: `sudo systemctl restart docker`

## Getting Started

### Prerequisites

- Docker and Docker Compose
- Git (optional)

### Setup

1. **Clone or create from this template**

2. **Create environment file**
   ```bash
   cp env_files/.env.example env_files/.env
   ```

   Edit `env_files/.env` and update the values:
   - `SECRET_KEY` - Generate a secure secret key
   - `DEFAULT_SUPER_USER` - Your admin email
   - `DEFAULT_SUPER_USER_PASSWORD` - Your admin password
   - Other settings as needed

3. **Build and start the containers**
   ```bash
   docker compose up --build
   ```

4. **Access the application**
   - Web: http://localhost:8001
   - Admin: http://localhost:8001/admin

### Docker Commands

```bash
# Start services
docker compose up

# Start in detached mode
docker compose up -d

# Stop services
docker compose down

# View logs
docker compose logs -f

# Run Django management commands
docker compose exec web python manage.py <command>

# Create migrations
docker compose exec web python manage.py makemigrations

# Run migrations
docker compose exec web python manage.py migrate

# Create superuser
docker compose exec web python manage.py createsuperuser

# Run tests
docker compose exec web python manage.py test

# Access Django shell
docker compose exec web python manage.py shell

# Access PostgreSQL
docker compose exec db psql -U djangoadmin -d app-db
```

## Services

### Web
- Django development server
- Runs on port 8001
- Auto-creates superuser on startup
- Hot-reload enabled with volume mounting

### Worker
- Celery worker for background tasks
- Processes tasks from Redis queue

### Database (PostgreSQL)
- PostgreSQL 16
- Persistent volume for data
- Accessible on port 5433 (host)

### Redis
- Redis 7 for caching and Celery broker
- Health checks configured

## Development

### Adding New Apps

```bash
docker compose exec web python manage.py startapp <app_name>
```

Then add the app to `INSTALLED_APPS` in `app/core/config/base.py`

### Running Tests

```bash
docker compose exec web python manage.py test
```

### Code Formatting

Black is included in development dependencies:

```bash
docker compose exec web black .
```

## Production Deployment

1. Update `env_files/.env`:
   - Set `DEBUG=False`
   - Generate a secure `SECRET_KEY`
   - Update `ALLOWED_HOSTS`
   - Update `CSRF_TRUSTED_ORIGINS`

2. Create production settings:
   - Create `app/core/config/prod_settings.py`
   - Update security settings as needed

3. Use a production-ready web server (Gunicorn/uWSGI)

4. Set up proper SSL/TLS certificates

5. Use environment-specific docker-compose files

## Customization

### Database
Change database settings in `env_files/.env`:
```
DATABASE_URL=postgres://user:password@host:port/dbname
```

### User Model
The custom `AppUser` model is in `app/users/models.py`. Customize as needed before first migration.

### Static Files
Place static files in `app/core/static/` directories:
- CSS: `app/core/static/css/`
- JavaScript: `app/core/static/js/`
- Images: `app/core/static/images/`

## License

This is a template project - customize as needed for your use case.
