from setuptools import find_packages, setup

package_name = 'task_1'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
	('share/' + package_name + '/launch', ['launch/pub_sub_launch.py'])
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='me597-kkolani',
    maintainer_email='kkolani@purdue.edu',
    description='Time elapsed since called publisher',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
                'talker = task_1.publisher:main',
                'listener = task_1.subscriber:main',
        ],
    },
)
