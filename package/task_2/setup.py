from setuptools import find_packages, setup

package_name = 'task_2'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/service_launch.py'])
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='me597-kkolani',
    maintainer_email='kkolani@purdue.edu',
    description='pub_sub custom messages',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
                'talker = task_2.t2_publisher:main',
		'listener = task_2.t2_subscriber:main',
		'service = task_2.t2_service_server:main',
		'client = task_2.t2_client:main',
        ],
    },
)
