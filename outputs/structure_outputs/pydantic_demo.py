from pydantic import BaseModel,Field
from typing import Optional

class Student(BaseModel):
    
    name: str = 'rajnesh'
    age: Optional[int] = None
    cgpa: float = Field(gt=0,lt=10,default=5,description='A Decimal value representing the cgpa of the student')
        
new_student = {'age':'32'}
student = Student(**new_student)
student_dict = dict(student)
print(student_dict['age'])
